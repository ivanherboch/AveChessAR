#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <string>
#include <thread>

#include "bitboard.h"
#include "misc.h"
#include "position.h"
#include "tune.h"
#include "types.h"
#include "uci.h"

#define LOG_TAG "StockfishJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

class QueueInBuf : public std::streambuf {
public:
    void push(const std::string& line) {
        std::lock_guard<std::mutex> lock(mtx_);
        queue_.push_back(line + "\n");
        cv_.notify_one();
    }

    void close() {
        std::lock_guard<std::mutex> lock(mtx_);
        closed_ = true;
        cv_.notify_all();
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mtx_);
        queue_.clear();
        current_.clear();
        closed_ = false;
        setg(nullptr, nullptr, nullptr);
    }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) {
            return traits_type::to_int_type(*gptr());
        }
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this]() { return !queue_.empty() || closed_; });
        if (queue_.empty()) {
            return traits_type::eof();
        }
        current_ = std::move(queue_.front());
        queue_.pop_front();
        setg(&current_[0], &current_[0], &current_[0] + current_.size());
        return traits_type::to_int_type(*gptr());
    }

private:
    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    std::string current_;
    bool closed_ = false;
};

class QueueOutBuf : public std::streambuf {
public:
    bool pop(std::string& outLine) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this]() { return !lines_.empty() || closed_; });
        if (lines_.empty()) {
            return false;
        }
        outLine = std::move(lines_.front());
        lines_.pop_front();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mtx_);
        closed_ = true;
        cv_.notify_all();
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mtx_);
        lines_.clear();
        buffer_.clear();
        closed_ = false;
    }

protected:
    int_type overflow(int_type ch) override {
        if (ch == traits_type::eof()) {
            return traits_type::not_eof(ch);
        }
        char c = static_cast<char>(ch);
        std::lock_guard<std::mutex> lock(mtx_);
        if (c == '\n') {
            if (!buffer_.empty() && buffer_.back() == '\r') {
                buffer_.pop_back();
            }
            lines_.push_back(std::move(buffer_));
            buffer_.clear();
            cv_.notify_one();
        } else {
            buffer_.push_back(c);
        }
        return ch;
    }

    std::streamsize xsputn(const char* s, std::streamsize count) override {
        std::lock_guard<std::mutex> lock(mtx_);
        for (std::streamsize i = 0; i < count; ++i) {
            char c = s[i];
            if (c == '\n') {
                if (!buffer_.empty() && buffer_.back() == '\r') {
                    buffer_.pop_back();
                }
                lines_.push_back(std::move(buffer_));
                buffer_.clear();
                cv_.notify_one();
            } else {
                buffer_.push_back(c);
            }
        }
        return count;
    }

private:
    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<std::string> lines_;
    std::string buffer_;
    bool closed_ = false;
};

std::mutex g_lifecycleMtx;
std::once_flag g_initOnce;
std::thread g_engineThread;
std::atomic<bool> g_running{false};
QueueInBuf g_inBuf;
QueueOutBuf g_outBuf;
std::streambuf* g_origCin = nullptr;
std::streambuf* g_origCout = nullptr;

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_chessar_offline_engine_StockfishNative_nativeStart(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_lifecycleMtx);
    if (g_running.load()) {
        return JNI_TRUE;
    }

    g_inBuf.reset();
    g_outBuf.reset();

    g_origCin = std::cin.rdbuf(&g_inBuf);
    g_origCout = std::cout.rdbuf(&g_outBuf);
    g_running.store(true);

    g_engineThread = std::thread([]() {
        std::call_once(g_initOnce, []() {
            Stockfish::Bitboards::init();
            Stockfish::Position::init();
        });

        char progName[] = "stockfish";
        char* argv[] = {progName, nullptr};
        Stockfish::UCIEngine uci(1, argv);
        Stockfish::Tune::init(uci.engine_options());

        LOGI("Stockfish UCI loop started");
        uci.loop();
        LOGI("Stockfish UCI loop exited");

        g_outBuf.close();
        g_running.store(false);
    });

    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_chessar_offline_engine_StockfishNative_nativeSendCommand(
    JNIEnv* env, jobject, jstring jcmd) {
    if (jcmd == nullptr) return;
    const char* chars = env->GetStringUTFChars(jcmd, nullptr);
    if (chars != nullptr) {
        g_inBuf.push(std::string(chars));
        env->ReleaseStringUTFChars(jcmd, chars);
    }
}

JNIEXPORT jstring JNICALL
Java_com_chessar_offline_engine_StockfishNative_nativeReadLine(JNIEnv* env, jobject) {
    std::string line;
    if (!g_outBuf.pop(line)) {
        return nullptr;
    }
    return env->NewStringUTF(line.c_str());
}

JNIEXPORT void JNICALL
Java_com_chessar_offline_engine_StockfishNative_nativeStop(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_lifecycleMtx);
    if (!g_running.load() && !g_engineThread.joinable()) {
        return;
    }
    g_inBuf.push("quit");
    g_inBuf.close();
    if (g_engineThread.joinable()) {
        g_engineThread.join();
    }
    if (g_origCin != nullptr) {
        std::cin.rdbuf(g_origCin);
        g_origCin = nullptr;
    }
    if (g_origCout != nullptr) {
        std::cout.rdbuf(g_origCout);
        g_origCout = nullptr;
    }
    g_outBuf.close();
    g_running.store(false);
}

} // extern "C"
