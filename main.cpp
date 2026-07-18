#include<opencv2/opencv.hpp>
#include<opencv2/dnn.hpp>
#include <iostream>
#include <thread>
#include <mutex>
#include <vector>
#include <string>
#include <condition_variable>
#include <atomic>
#include <functional>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <cstdint>
#include <sys/ioctl.h>
#include <cerrno>
//#include "SerialSender.h"

using namespace cv;
using namespace cv::dnn;
using namespace std;

// ================= 配置 =================
const string MODEL_PATH = "/home/m/opencv_test/crane.onnx";
const int INPUT_WIDTH = 640;
const int INPUT_HEIGHT = 640;
const float CONF_THRESHOLD = 0.5f;
const float NMS_THRESHOLD = 0.45f;
const int NUM_CLASSES = 8;

// ================= 全局变量 =================
VideoCapture cap;
VideoCapture m_cap;

atomic<bool> running{ true };

mutex frameMutex;//锁//
mutex m_frameMutex;
mutex resultMutex;
mutex m_resultMutex;//锁//
condition_variable frameCond;
condition_variable m_frameCond;

Mat latestFrame;
Mat m_latestFrame;
bool newFrameAvailable = false;
bool m_newFrameAvailable = false;

vector<Rect> latestBoxes;
vector<int> latestClassIds;
vector<float> latestConfs;
vector<Rect> m_latestBoxes;
vector<int> m_latestClassIds;
vector<float> m_latestConfs;

vector<string> classNames;

// ================= 预处理 =================
struct PreprocessInfo
{
    Mat image;
    float scaleX;
    float scaleY;
};

PreprocessInfo preprocessImage(const Mat& img, int newWidth, int newHeight)
{
    float scaleX = (float)img.cols / newWidth;//摄像头原始的宽/训练时的宽   //
    float scaleY = (float)img.rows / newHeight;

    Mat resized;
    resize(img, resized, Size(newWidth, newHeight));

    Mat rgb;
    cvtColor(resized, rgb, COLOR_BGR2RGB);

    return { rgb, scaleX, scaleY };
}

// ================= 推理线程1 =================
void inferenceThread(
    mutex& frameMutex,
    Mat& latestFrame,
    condition_variable& frameCond,
    bool& newFrameAvailable,
    mutex& resultMutex,
    vector<Rect>& latestBoxes,
    vector<int>& latestClassIds,
    vector<float>& latestConfs)
{
    Net net = readNetFromONNX(MODEL_PATH);

    if (net.empty())
    {
        cerr << "Failed to load ONNX model!" << endl;
        running = false;
        return;
    }

    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    cout << "Model loaded successfully!" << endl;

    while (running)
    {
        Mat currentFrame;

        // ===== 获取帧 =====
        {
            unique_lock<mutex> lock(frameMutex);
            frameCond.wait(lock, [&newFrameAvailable] {
                return newFrameAvailable || !running;
                });

            if (!running) break;

            latestFrame.copyTo(currentFrame);
            newFrameAvailable = false;
        }

        // ===== 预处理 =====
        PreprocessInfo pi = preprocessImage(currentFrame, INPUT_WIDTH, INPUT_HEIGHT);//相当于处理成训练时的图像//

        Mat blob = blobFromImage(
            pi.image,
            1.0 / 255.0,
            Size(),
            Scalar(),
            false,
            false
        );

        net.setInput(blob);

        // ===== 推理 =====
        vector<Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());

        if (outputs.empty())
            continue;

        Mat output0 = outputs[0];
        int dimensions = output0.size[1];//通道维度12
        int rows = output0.size[2];//预测框维度8400

        Mat output = Mat(dimensions, rows, CV_32F, output0.ptr<float>()).t();

        vector<int> classIds;//类别编号
        vector<float> confidences;//置信度
        vector<Rect> boxes;//原图上的坐标

        // ===== 解析 =====
        for (int i = 0; i < rows; i++)
        {
            float* data = output.ptr<float>(i);

            float cx = data[0];//中心点x//
            float cy = data[1];//中心点y//
            float w = data[2];//宽//
            float h = data[3];//高//

            Mat scores(1, NUM_CLASSES, CV_32F, data + 4);//1行 8列 每个分数是 32 位浮点数 最后一个是偏移指向第一个类别//

            Point classIdPoint;//用来接最大值在哪个位置//
            double maxClassScore;//用来接最大值是多少//

            minMaxLoc(scores, 0, &maxClassScore, 0, &classIdPoint);//找出类的最大值和最大值的位置

            if (maxClassScore > CONF_THRESHOLD)
            {
                int classId = classIdPoint.x;

                // ===== 还原坐标 =====
                float x = cx * pi.scaleX;
                float y = cy * pi.scaleY;

                float width = w * pi.scaleX;
                float height = h * pi.scaleY;//还原在摄像头的图像上

                float left = x - width * 0.5f;
                float top = y - height * 0.5f;//算出左上角的坐标

                left = max(0.0f, min(left, (float)currentFrame.cols - 1));//边界裁剪防止框飞到屏幕外导致程序崩溃
                top = max(0.0f, min(top, (float)currentFrame.rows - 1));
                width = max(0.0f, min(width, (float)currentFrame.cols - left));
                height = max(0.0f, min(height, (float)currentFrame.rows - top));

                classIds.push_back(classId);
                confidences.push_back((float)maxClassScore);
                boxes.push_back(Rect((int)left, (int)top, (int)width, (int)height));
            }
        }

        // ===== NMS =====
        vector<int> indices;//存boxes数组的下标

        if (!boxes.empty())
        {
            NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD, indices);//所有候选框，每个框的阈值，低于这个阈值直接淘汰，重叠超过就合并。
        }

        // ===== 保存结果 =====
        {
            lock_guard<mutex> lock(resultMutex);

            latestBoxes.clear();//清空上一次推理的结果
            latestClassIds.clear();
            latestConfs.clear();

            for (int idx : indices)
            {
                latestBoxes.push_back(boxes[idx]);
                latestClassIds.push_back(classIds[idx]);
                latestConfs.push_back(confidences[idx]);
            }
        }
    }
}

void captureThread(VideoCapture& cap, Mat& latestFrame,
    mutex& mtx, condition_variable& cond,
    bool& newFrameAvailable)
{
    while (running)
    {
        Mat frame;
        cap >> frame;
        if (frame.empty()) continue;

        {
            lock_guard<mutex> lock(mtx);
            frame.copyTo(latestFrame);
            newFrameAvailable = true;
        }
        cond.notify_one();
    }
}
// ================= 实时摄像头检测 =================
int runCamera()
{
    //SerialSender serial;

   /*if (!serial.open("/dev/ttyUSB0", 115200)) {
        std::cerr << "串口打开失败" << std::endl;
        return 1;
    }*/
    cap.open(2);//数字
    m_cap.open(4);//豆子

    if (!cap.isOpened()&&!m_cap.isOpened())
    {
        cerr << "Failed to open camera!" << endl;
        return -1;
    }
    cout << "Camera opened successfully!" << endl;
    thread captureThread0(
        captureThread,
        ref(cap),
        ref(latestFrame),
        ref(frameMutex),
        ref(frameCond),
        ref(newFrameAvailable)
    );
    thread captureThread1(
        captureThread,
        ref(m_cap),
        ref(m_latestFrame),
        ref(m_frameMutex),
        ref(m_frameCond),
        ref(m_newFrameAvailable)
    );
    thread t0(inferenceThread,
        ref(frameMutex),
        ref(latestFrame),
        ref(frameCond),
        ref(newFrameAvailable),
        ref(resultMutex),
        ref(latestBoxes),
        ref(latestClassIds),
        ref(latestConfs));
    thread t1(inferenceThread,
        ref(m_frameMutex),
        ref(m_latestFrame),
        ref(m_frameCond),
        ref(m_newFrameAvailable),
        ref(m_resultMutex),
        ref(m_latestBoxes),
        ref(m_latestClassIds),
        ref(m_latestConfs));
    namedWindow("摄像头1", WINDOW_AUTOSIZE);
    namedWindow("摄像头2", WINDOW_AUTOSIZE);

    while (running)
    {
        Mat frame0;
        vector<Rect> drawBoxes;
        vector<int> drawIds;
        vector<float> drawConfs;
        {
            lock_guard<mutex> lock(frameMutex);
            latestFrame.copyTo(frame0);
        }
        if (frame0.empty())
        {
            waitKey(1);
            continue;   
        }
        {
            lock_guard<mutex> lock(resultMutex);
            drawBoxes = latestBoxes;//坐标
            drawIds = latestClassIds;//类
            drawConfs = latestConfs;//置信度
        }

        for (size_t i = 0; i < drawBoxes.size(); i++)//size_t无符号整数//
        {
            if (drawIds[i] >= 0 && drawIds[i] < classNames.size())
            {
                rectangle(frame0, drawBoxes[i], Scalar(0, 255, 0), 2);
                string label = classNames[drawIds[i]] + " " + format("%.2f", drawConfs[i]);
                putText(frame0, label,
                    Point(drawBoxes[i].x, drawBoxes[i].y > 20 ? drawBoxes[i].y - 10 : drawBoxes[i].y + 20),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 0, 255), 2);
               // string result = classNames[drawIds[i]];
        /*if(result == "1")
        {
            serial.sendDigits("1");
        }
        else if(result == "2")
        {
            serial.sendDigits("2");
        }
        else if(result == "3")
        {
            serial.sendDigits("3");
        }else if(result == "4"){

            serial.sendDigits("4");
        }else if(result =="5"){

            serial.sendDigits("5");
        }*/
            }
        }

        imshow("摄像头1", frame0);
       Mat frame1;
        vector<Rect> m_drawBoxes;
        vector<int> m_drawIds;
        vector<float> m_drawConfs;
        {
            lock_guard<mutex> lock(m_frameMutex);
            m_latestFrame.copyTo(frame1);
        }
        if (frame1.empty())
        {
            waitKey(1);
            continue;
        }
        {
            lock_guard<mutex> lock(m_resultMutex);
            m_drawBoxes = m_latestBoxes;//坐标
            m_drawIds = m_latestClassIds;//类
            m_drawConfs = m_latestConfs;//置信度
        }
        for (size_t i = 0; i < m_drawBoxes.size(); i++)//size_t无符号整数//
        {
            if (m_drawIds[i] >= 0 && m_drawIds[i] < classNames.size())
            {
                rectangle(frame1, m_drawBoxes[i], Scalar(0, 255, 0), 2);
                string m_label = classNames[m_drawIds[i]] + " " + format("%.2f", m_drawConfs[i]);
                putText(frame1, m_label,
                    Point(m_drawBoxes[i].x, m_drawBoxes[i].y > 20 ? m_drawBoxes[i].y - 10 : m_drawBoxes[i].y + 20),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 0, 255), 2);
                //string m_result = classNames[m_drawIds[i]];
              /*if(m_result == "W")
            {
                serial.sendBeans("W");
            }
            else if(m_result == "Y")
            {
                serial.sendBeans("Y");
            }
            else if(m_result == "G")
            {
                serial.sendBeans("G");
            }*/

            }
        }
        imshow("摄像头2", frame1);
        if (waitKey(1) == 27)
            break;
    }

    running = false;
    frameCond.notify_all();
    m_frameCond.notify_all();
    captureThread0.join();
    captureThread1.join();
    t0.join();
    t1.join();
    cap.release();
    m_cap.release();
    destroyAllWindows();
    //serial.close();
    return 0;
}

// ================= 主函数 =================
int main(int argc, char** argv)
{
    classNames = {
        "1", "2", "3", "4", "5",
        "W", "Y", "G"
    };

        // 实时摄像头模式
        return runCamera();
}
