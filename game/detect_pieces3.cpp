// Apply detect_pieces3.json without the Python/Qt tuning dialog.
// Build: cmake -S game -B game/build && cmake --build game/build -j
// Run: game/build/detect_pieces3 --colors blue,red
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Contour = std::vector<cv::Point>;
using Box = std::array<cv::Point2d, 4>;
constexpr const char* WINDOW = "Pieces - Original / detection blend";

struct ColorSettings {
    int hMin, hMax, sMin, sMax, vMin, vMax;
    int opening, closing, blur, angleStep, offsetPercent;
    double minArea, maxArea, circularity, profileWeight, minSymmetry, minConfidence, baseOffset;
};
struct Settings {
    std::map<std::string, ColorSettings> colors;
    int blend = 100;
};

Settings loadSettings(const std::string& path) {
    cv::FileStorage file(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!file.isOpened()) throw std::runtime_error("Cannot open settings: " + path);
    auto number = [](const cv::FileNode& node, const std::string& key, double low, double high,
                     bool integer = false, std::optional<double> fallback = std::nullopt) {
        auto value = node[key];
        if (value.empty() && fallback) return *fallback;
        if (!value.isInt() && !value.isReal()) throw std::runtime_error("Missing/nonnumeric setting: " + key);
        double result = static_cast<double>(value);
        if (!std::isfinite(result) || result < low || result > high ||
            (integer && result != std::round(result)))
            throw std::runtime_error("Invalid setting: " + key);
        return result;
    };
    auto root = file.root();
    number(root, "version", 1, 1, true);
    Settings settings;
    settings.blend = static_cast<int>(number(root, "blend_percent", 0, 100, true, 100));
    for (const auto* name : {"yellow", "blue", "black", "red"}) {
        auto node = root["colors"][name];
        if (!node.isMap()) throw std::runtime_error(std::string("Missing color: ") + name);
        auto integer = [&](const char* key, int low, int high) {
            return static_cast<int>(number(node, key, low, high, true));
        };
        ColorSettings p{};
        p.hMin = integer("h_min", 0, 179); p.hMax = integer("h_max", 0, 179);
        p.sMin = integer("s_min", 0, 255); p.sMax = integer("s_max", 0, 255);
        p.vMin = integer("v_min", 0, 255); p.vMax = integer("v_max", 0, 255);
        p.opening = integer("opening_radius", 0, 10); p.closing = integer("closing_radius", 0, 10);
        p.blur = integer("blur_kernel", 1, 31);
        p.minArea = number(node, "min_area", 0, 100000, true);
        p.maxArea = number(node, "max_area", 1, 100000, true);
        p.circularity = number(node, "min_circularity", 0, 1);
        p.angleStep = integer("axis_angle_step", 1, 15);
        p.offsetPercent = integer("axis_offset_percent", 0, 20);
        p.profileWeight = number(node, "axis_profile_weight", 0, 1);
        p.minSymmetry = number(node, "axis_min_symmetry", 0, 1);
        p.minConfidence = number(node, "axis_min_confidence", 0, 1);
        p.baseOffset = number(node, "base_offset_percent", 0, 100, true, 50);
        if (p.sMin > p.sMax || p.vMin > p.vMax || p.minArea > p.maxArea || p.blur % 2 == 0)
            throw std::runtime_error(std::string("Invalid bounds/blur kernel for ") + name);
        settings.colors.emplace(name, p);
    }
    return settings;
}

cv::Mat makeMask(const cv::Mat& hsv, const ColorSettings& p) {
    cv::Mat mask;
    if (p.hMin <= p.hMax) {
        cv::inRange(hsv, cv::Scalar(p.hMin,p.sMin,p.vMin), cv::Scalar(p.hMax,p.sMax,p.vMax), mask);
    } else {
        cv::Mat upper;
        cv::inRange(hsv, cv::Scalar(0,p.sMin,p.vMin), cv::Scalar(p.hMax,p.sMax,p.vMax), mask);
        cv::inRange(hsv, cv::Scalar(p.hMin,p.sMin,p.vMin), cv::Scalar(179,p.sMax,p.vMax), upper);
        cv::bitwise_or(mask, upper, mask);
    }
    for (auto [radius, operation] : {std::pair{p.opening, cv::MORPH_OPEN}, {p.closing, cv::MORPH_CLOSE}}) {
        if (radius > 0) cv::morphologyEx(mask, mask, operation,
            cv::getStructuringElement(cv::MORPH_ELLIPSE, {2*radius+1, 2*radius+1}));
    }
    cv::medianBlur(mask, mask, p.blur);
    return mask;
}

std::vector<Contour> findPieces(const cv::Mat& mask, const ColorSettings& p) {
    std::vector<Contour> contours, accepted;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours) {
        double area = cv::contourArea(contour), perimeter = cv::arcLength(contour, true);
        if (area > 0 && perimeter > 0 && area >= p.minArea && area <= p.maxArea &&
            std::min(1.0, 4*CV_PI*area/(perimeter*perimeter)) >= p.circularity)
            accepted.push_back(contour);
    }
    return accepted;
}

// Same smoothed, 64-sample base/neck/head width-profile heuristic as the Python tool.
double pawnProfile(const std::vector<int>& widths) {
    if (widths.size() < 8) return 0;
    std::array<double,64> raw{}, profile{};
    for (int i = 0; i < 64; ++i) {
        double position = i * (widths.size()-1) / 63.0;
        auto left = static_cast<std::size_t>(position);
        double fraction = position - left;
        raw[i] = widths[left]*(1-fraction) + widths[std::min(left+1,widths.size()-1)]*fraction;
    }
    for (int i=0; i<64; ++i)
        for (int j=-2; j<=2; ++j) profile[i] += raw[std::clamp(i+j,0,63)]/5;
    double maximum = *std::max_element(profile.begin(),profile.end());
    if (maximum <= 0) return 0;
    for (auto& value : profile) value /= maximum;
    double best = 0;
    for (int order=0; order<2; ++order) {
        if (order) std::reverse(profile.begin(),profile.end());
        auto peak = [&](int begin,int end) {
            return static_cast<int>(std::max_element(profile.begin()+begin,profile.begin()+end)-profile.begin());
        };
        int head = peak(4,26), base = peak(39,60);
        if (profile[base] < .8*profile[head]) continue;
        int neck = static_cast<int>(std::min_element(profile.begin()+head+3,profile.begin()+base-2)-profile.begin());
        double contrast = std::max(0.0,std::min(profile[head],profile[base])-profile[neck]);
        double backwards = 0;
        for (int i=neck; i<base; ++i) backwards += std::max(0.0,profile[i]-profile[i+1]);
        best = std::max(best,contrast/(1+4*backwards));
    }
    return best;
}

struct Axis { cv::Point start, end; double mirror, profile, confidence; };
struct Candidate { int angle, offset; double mirror, profile, score; };

std::optional<Axis> fitAxis(const Contour& contour, const ColorSettings& p) {
    auto bounds = cv::boundingRect(contour);
    if (std::min(bounds.width,bounds.height)<3) return std::nullopt;
    double scale = std::min(1.0,96.0/std::max(bounds.width,bounds.height));
    Contour small;
    std::vector<cv::Point2d> scaled;
    for (auto point : contour) {
        cv::Point2d q((point.x-bounds.x)*scale+1,(point.y-bounds.y)*scale+1);
        scaled.push_back(q); small.emplace_back(cvRound(q.x),cvRound(q.y));
    }
    cv::Mat silhouette = cv::Mat::zeros(static_cast<int>(std::ceil((bounds.height-1)*scale))+3,
                                       static_cast<int>(std::ceil((bounds.width-1)*scale))+3,CV_8U);
    cv::fillPoly(silhouette,std::vector<Contour>{small},255);
    auto moments = cv::moments(silhouette,true);
    if (moments.m00<9) return std::nullopt;
    cv::Point2d center(moments.m10/moments.m00,moments.m01/moments.m00);
    double radius=0;
    for (auto point:scaled) radius=std::max(radius,cv::norm(point-center));
    int side=2*static_cast<int>(std::ceil(radius))+5;
    double middle=(side-1)/2.0;
    int offsetLimit=cvRound(p.offsetPercent/100.0*std::max(bounds.width,bounds.height)*scale);
    auto evaluate = [&](int angle) {
        double radians=angle*CV_PI/180;
        cv::Point2d direction(std::cos(radians),std::sin(radians)), normal(-direction.y,direction.x);
        cv::Matx23f transform(static_cast<float>(normal.x),static_cast<float>(normal.y),static_cast<float>(middle-normal.dot(center)),
                             static_cast<float>(direction.x),static_cast<float>(direction.y),static_cast<float>(middle-direction.dot(center)));
        cv::Mat aligned;
        cv::warpAffine(silhouette,aligned,transform,{side,side},cv::INTER_NEAREST);
        std::vector<int> widths;
        std::vector<cv::Point> pixels;
        for (int y=0;y<side;++y) {
            const auto* row=aligned.ptr<uchar>(y);
            int left=side,right=-1;
            for (int x=0;x<side;++x) if (row[x]) {
                left=std::min(left,x); right=x; pixels.emplace_back(x,y);
            }
            if (right>=left) widths.push_back(right-left+1);
        }
        double profile=pawnProfile(widths);
        double elongation=std::clamp((static_cast<double>(widths.size()) / *std::max_element(widths.begin(),widths.end())-1)/2,0.0,1.0);
        Candidate best{angle,0,0,profile,-std::numeric_limits<double>::infinity()};
        for (int offset=-offsetLimit;offset<=offsetLimit;++offset) {
            int overlap=0;
            for (auto pixel:pixels) {
                int reflectedX=side-1-pixel.x+2*offset;
                if (reflectedX>=0 && reflectedX<side && aligned.ptr<uchar>(pixel.y)[reflectedX]) ++overlap;
            }
            double mirror=overlap/(2.0*pixels.size()-overlap);
            double score=mirror+p.profileWeight*profile+.02*elongation-.002*std::abs(offset)/std::max(1,offsetLimit);
            if (score>best.score) best={angle,offset,mirror,profile,score};
        }
        return best;
    };
    std::vector<Candidate> candidates;
    auto bestCandidate = [&]() { return *std::max_element(candidates.begin(),candidates.end(),
        [](const Candidate& a,const Candidate& b){return a.score<b.score;}); };
    for (int angle=0;angle<180;angle+=p.angleStep) candidates.push_back(evaluate(angle));
    int coarse=bestCandidate().angle;
    for (int delta=1-p.angleStep;delta<p.angleStep;++delta) {
        int angle=(coarse+delta+180)%180;
        if (std::none_of(candidates.begin(),candidates.end(),[&](const Candidate& c){return c.angle==angle;}))
            candidates.push_back(evaluate(angle));
    }
    auto best=bestCandidate();
    double alternative=-std::numeric_limits<double>::infinity();
    for (const auto& candidate:candidates) {
        int difference=std::abs(candidate.angle-best.angle);
        if (std::min(difference,180-difference)>=20) alternative=std::max(alternative,candidate.score);
    }
    double confidence=std::min(1.0,std::max(0.0,best.score-alternative)/.08)*best.mirror;
    if (best.mirror<p.minSymmetry || confidence<p.minConfidence) return std::nullopt;
    double radians=best.angle*CV_PI/180;
    cv::Point2d direction(std::cos(radians),std::sin(radians)),normal(-direction.y,direction.x);
    cv::Point2d anchor=(center-cv::Point2d(1,1))/scale+cv::Point2d(bounds.x,bounds.y)+normal*(best.offset/scale);
    double low=std::numeric_limits<double>::infinity(),high=-low;
    for (auto point:contour) {
        double along=(cv::Point2d(point)-anchor).dot(direction);
        low=std::min(low,along);high=std::max(high,along);
    }
    return Axis{anchor+direction*low,anchor+direction*high,best.mirror,best.profile,confidence};
}

Box fitRectangle(const Contour& contour,const Axis& axis) {
    cv::Point2d origin(axis.start),direction=cv::Point2d(axis.end)-origin;
    direction/=cv::norm(direction);
    cv::Point2d normal(-direction.y,direction.x);
    double low=std::numeric_limits<double>::infinity(),high=-low,halfWidth=0;
    for (auto point:contour) {
        auto relative=cv::Point2d(point)-origin;
        low=std::min(low,relative.dot(direction));high=std::max(high,relative.dot(direction));
        halfWidth=std::max(halfWidth,std::abs(relative.dot(normal)));
    }
    return {origin+direction*low-normal*halfWidth,origin+direction*high-normal*halfWidth,
            origin+direction*high+normal*halfWidth,origin+direction*low+normal*halfWidth};
}
struct Measurement {
    double width,height,first=0,second=0;
    std::array<cv::Point2d,2> divider;
    std::optional<std::array<cv::Point2d,2>> base;
};
Measurement measure(Box box,const Contour& contour,const cv::Mat& mask) {
    double a=cv::norm(box[1]-box[0]),b=cv::norm(box[3]-box[0]);
    if (b>a) { std::swap(box[1],box[3]);std::swap(a,b); }
    Measurement result{};
    result.width=b;result.height=a;
    result.divider={(box[0]+box[1])*.5,(box[3]+box[2])*.5};
    auto direction=(box[1]-box[0])/a;
    auto roi=cv::boundingRect(contour)&cv::Rect(0,0,mask.cols,mask.rows);
    cv::Mat region=cv::Mat::zeros(roi.size(),CV_8U);
    Contour local;
    for (auto point:contour) local.push_back(point-roi.tl());
    cv::fillPoly(region,std::vector<Contour>{local},255);
    cv::bitwise_and(region,mask(roi),region);
    for (int y=0;y<region.rows;++y) for (int x=0;x<region.cols;++x) if (region.ptr<uchar>(y)[x]) {
        double distance=(cv::Point2d(x+roi.x,y+roi.y)-box[0]).dot(direction)-a/2;
        if (std::abs(distance)<=1e-6) { result.first+=.5;result.second+=.5; }
        else if (distance<0) ++result.first;
        else ++result.second;
    }
    if (result.first>result.second) result.base=std::array{box[0],box[3]};
    else if (result.second>result.first) result.base=std::array{box[1],box[2]};
    return result;
}
std::optional<cv::Point2d> baseCenter(const Axis& axis,const Measurement& m,double offsetPercent) {
    cv::Point2d start(axis.start),end(axis.end),center=(start+end)*.5;
    double t=std::clamp((m.height/m.width-1.05)/.7,0.0,1.0)*offsetPercent/100;
    if (t==0) return center;
    if (!m.base) return std::nullopt;
    double towards=(((*m.base)[0]+(*m.base)[1])*.5-center).dot(end-start);
    if (std::abs(towards)<=1e-6) return std::nullopt;
    return center+((towards>0 ? end:start)-center)*t;
}
void text(cv::Mat& image,const std::string& label,cv::Point position,double scale=.4) {
    cv::putText(image,label,position,cv::FONT_HERSHEY_SIMPLEX,scale,{0,0,0},3,cv::LINE_AA);
    cv::putText(image,label,position,cv::FONT_HERSHEY_SIMPLEX,scale,{255,255,255},1,cv::LINE_AA);
}
void drawPiece(cv::Mat& result,const Contour& contour,const cv::Mat& mask,const ColorSettings& p,const Axis& axis) {
    auto box=fitRectangle(contour,axis);
    auto m=measure(box,contour,mask);
    if (m.width<=0 || m.height<=0) return;
    cv::line(result,m.divider[0],m.divider[1],{180,180,180},1,cv::LINE_AA);
    if (m.base) cv::line(result,(*m.base)[0],(*m.base)[1],{255,0,255},5,cv::LINE_AA);
    std::string label=cv::format("W:%.0f H:%.0f ratio:%.2f",m.width,m.height,m.height/m.width);
    if (!m.base) label+=" tie";
    double left=box[0].x,top=box[0].y;
    Contour corners;
    for (auto point:box) {
        corners.emplace_back(cvRound(point.x),cvRound(point.y));
        left=std::min(left,point.x);top=std::min(top,point.y);
    }
    int baseline=0;
    auto size=cv::getTextSize(label,cv::FONT_HERSHEY_SIMPLEX,.4,1,&baseline);
    text(result,label,{std::max(0,std::min(cvRound(left),result.cols-size.width-1)),
                       std::max(size.height+1,std::min(cvRound(top)-6,result.rows-baseline-1))});
    // The yellow outline is above the thick magenta base marker.
    cv::polylines(result,std::vector<Contour>{corners},true,{0,255,255},2,cv::LINE_AA);
    cv::line(result,axis.start,axis.end,{255,255,0},2,cv::LINE_AA);
    if (auto point=baseCenter(axis,m,p.baseOffset)) {
        cv::circle(result,*point,6,{0,0,0},cv::FILLED,cv::LINE_AA);
        cv::circle(result,*point,4,{255,255,255},cv::FILLED,cv::LINE_AA);
    }
}

class PieceDetector {
public:
    explicit PieceDetector(Settings settings):settings_(std::move(settings)) {}
    void setFrame(const cv::Mat& frame) { frame_=frame; }
    void setSettings(Settings settings) { settings_=std::move(settings); }

    // Frame/configuration belong to the detector; the checking/drawing call takes only colors.
    cv::Mat checkAndDraw(const std::vector<std::string>& colors={"blue"}) const {
        if (frame_.empty()) throw std::runtime_error("Set a frame before checking pieces.");
        cv::Mat hsv,combined=cv::Mat::zeros(frame_.size(),CV_8U);
        cv::cvtColor(frame_,hsv,cv::COLOR_BGR2HSV);
        struct Layer { std::string color;cv::Mat mask;std::vector<Contour> contours; };
        std::vector<Layer> layers;
        for (const auto& color:colors) {
            if (std::any_of(layers.begin(),layers.end(),[&](const Layer& layer){return layer.color==color;})) continue;
            auto it=settings_.colors.find(color);
            if (it==settings_.colors.end()) throw std::runtime_error("Unknown color: "+color);
            auto mask=makeMask(hsv,it->second);
            cv::bitwise_or(combined,mask,combined);
            layers.push_back({color,mask,findPieces(mask,it->second)});
        }
        cv::Mat result;
        cv::cvtColor(combined,result,cv::COLOR_GRAY2BGR);
        int pieces=0,axes=0;
        std::string names;
        for (const auto& layer:layers) {
            if (!names.empty()) names+=", ";
            names+=layer.color;
            cv::drawContours(result,layer.contours,-1,{0,255,0},2);
            pieces+=static_cast<int>(layer.contours.size());
            const auto& p=settings_.colors.at(layer.color);
            for (const auto& contour:layer.contours) if (auto axis=fitAxis(contour,p)) {
                if (axis->start==axis->end) continue;
                drawPiece(result,contour,layer.mask,p,*axis);
                ++axes;
            }
        }
        text(result,names+" | "+std::to_string(pieces)+" contours | "+std::to_string(axes)+" axes",
             {12,std::max(16,result.rows-12)},.5);
        return result;
    }
private:
    Settings settings_;
    cv::Mat frame_;
};

int main(int argc,char** argv) {
    try {
#ifdef DETECT_PIECES_SETTINGS_FILE
        std::string settingsPath=DETECT_PIECES_SETTINGS_FILE;
#else
        std::string settingsPath=(std::filesystem::path(__FILE__).parent_path()/"detect_pieces3.json").string();
#endif
        std::string camera="4",imagePath,outputPath;
        std::vector<std::string> colors={"blue"};
        for (int i=1;i<argc;++i) {
            std::string argument=argv[i];
            if (argument=="--help" || argument=="-h") {
                std::cout<<"Usage: detect_pieces3 [--camera INDEX|PATH] [--settings FILE] [--colors blue,red]\n"
                            "       detect_pieces3 --image INPUT --output OUTPUT [--settings FILE] [--colors blue,red]\n"
                            "Q/Esc: quit | Space: pause/resume | R: reload JSON | Detection %: blend preview\n"
                            "Default camera: 4; default colors: blue. This program never writes settings.\n";
                return 0;
            }
            if (i+1>=argc) throw std::runtime_error("Missing value for "+argument);
            std::string value=argv[++i];
            if (argument=="--camera") camera=value;
            else if (argument=="--settings") settingsPath=value;
            else if (argument=="--image") imagePath=value;
            else if (argument=="--output") outputPath=value;
            else if (argument=="--colors") {
                colors.clear();std::istringstream stream(value);std::string color;
                while (std::getline(stream,color,',')) {
                    if (color.empty()) throw std::runtime_error("Empty color name.");
                    colors.push_back(color);
                }
                if (colors.empty()) throw std::runtime_error("Choose at least one color.");
            } else throw std::runtime_error("Unknown argument: "+argument);
        }
        if (imagePath.empty()!=outputPath.empty()) throw std::runtime_error("Use --image and --output together.");
        Settings settings=loadSettings(settingsPath);
        for (const auto& color:colors) if (!settings.colors.count(color)) throw std::runtime_error("Unknown color: "+color);
        PieceDetector detector(settings);
        if (!imagePath.empty()) {
            auto frame=cv::imread(imagePath);
            if (frame.empty()) throw std::runtime_error("Cannot read image: "+imagePath);
            detector.setFrame(frame);
            cv::Mat output;
            double alpha=settings.blend/100.0;
            cv::addWeighted(frame,1-alpha,detector.checkAndDraw(colors),alpha,0,output);
            if (!cv::imwrite(outputPath,output)) throw std::runtime_error("Cannot write image: "+outputPath);
            return 0;
        }
        cv::VideoCapture source;
        if (!camera.empty() && camera.find_first_not_of("0123456789")==std::string::npos) source.open(std::stoi(camera));
        else source.open(camera);
        if (!source.isOpened()) throw std::runtime_error("Cannot open camera/source: "+camera);
        source.set(cv::CAP_PROP_FRAME_WIDTH,1920);source.set(cv::CAP_PROP_FRAME_HEIGHT,1080);
        cv::namedWindow(WINDOW,cv::WINDOW_NORMAL);
        cv::resizeWindow(WINDOW,960,540);
        int blend=settings.blend;
        cv::createTrackbar("Detection %",WINDOW,nullptr,100,
            [](int value,void* user){*static_cast<int*>(user)=value;},&blend);
        cv::setTrackbarPos("Detection %",WINDOW,blend);
        cv::Mat frame,result,display;
        bool paused=false,dirty=true;
        int previousBlend=-1;
        while (true) {
            if (!paused || frame.empty()) {
                if (!source.read(frame)) { std::cerr<<"Camera/source ended or failed to read.\n";break; }
                dirty=true;
            }
            bool redraw=dirty || blend!=previousBlend;
            if (dirty) { detector.setFrame(frame);result=detector.checkAndDraw(colors);dirty=false; }
            if (redraw) {
                double alpha=blend/100.0;
                cv::addWeighted(frame,1-alpha,result,alpha,0,display);
                cv::setWindowTitle(WINDOW,std::string("Pieces - ")+(paused?"PAUSED":"LIVE")+" - Original / detection blend");
                cv::imshow(WINDOW,display);previousBlend=blend;
            }
            int key=cv::waitKey(1)&255;
            if (key=='q' || key=='Q' || key==27 || cv::getWindowProperty(WINDOW,cv::WND_PROP_VISIBLE)<1) break;
            if (key==' ') { paused=!paused;previousBlend=-1; }
            if (key=='r' || key=='R') {
                try {
                    auto loaded=loadSettings(settingsPath);
                    detector.setSettings(loaded);settings=std::move(loaded);
                    blend=settings.blend;cv::setTrackbarPos("Detection %",WINDOW,blend);dirty=true;
                    std::cout<<"Reloaded "<<settingsPath<<'\n';
                } catch (const std::exception& error) { std::cerr<<"Reload failed: "<<error.what()<<'\n'; }
            }
        }
        cv::destroyAllWindows();
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';return 1;
    }
}
