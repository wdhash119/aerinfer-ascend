// proto/common.h — small shared utilities: json value, string helpers, logging.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <functional>
#include <memory>
#include <mutex>
#include <chrono>
#include <atomic>

namespace proto {

// ---------------------------------------------------------------------------
// Minimal JSON value (parser in json.cpp). Enough for API request/response.
// ---------------------------------------------------------------------------
class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() : type_(Type::Null) {}
    Json(bool b) : type_(Type::Bool), bool_(b) {}
    Json(double d) : type_(Type::Number), num_(d) {}
    Json(int i) : type_(Type::Number), num_(static_cast<double>(i)) {}
    Json(std::size_t i) : type_(Type::Number), num_(static_cast<double>(i)) {}
    Json(const char* s) : type_(Type::String), str_(s) {}
    Json(std::string s) : type_(Type::String), str_(std::move(s)) {}
    Json(std::string_view s) : type_(Type::String), str_(s) {}

    static Json array() { Json j; j.type_ = Type::Array; return j; }
    static Json object() { Json j; j.type_ = Type::Object; return j; }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool() const { return bool_; }
    double as_number() const { return num_; }
    int as_int() const { return static_cast<int>(num_); }
    std::size_t as_size() const { return static_cast<std::size_t>(num_); }
    const std::string& as_string() const { return str_; }
    const std::vector<Json>& as_array() const { return arr_; }
    std::vector<Json>& as_array() { return arr_; }

    // Object access. operator[] inserts null on missing key (object only).
    const Json& operator[](const std::string& key) const;
    Json& operator[](const std::string& key);
    // Non-inserting lookup; returns nullptr when absent.
    const Json* find(const std::string& key) const;
    bool contains(const std::string& key) const { return find(key) != nullptr; }

    void push_back(Json v) { arr_.push_back(std::move(v)); }
    std::size_t size() const {
        if (type_ == Type::Array) return arr_.size();
        if (type_ == Type::Object) return obj_.size();
        if (type_ == Type::String) return str_.size();
        return 0;
    }

    // Typed getters with defaults.
    std::string get_string(const std::string& key, const std::string& def = "") const;
    double get_number(const std::string& key, double def = 0) const;
    int get_int(const std::string& key, int def = 0) const;
    bool get_bool(const std::string& key, bool def = false) const;
    const std::vector<Json>& get_array(const std::string& key) const;

    std::string dump(int indent = -1) const;

    static Json parse(std::string_view text);

private:
    void dump_to(std::string& out, int indent, int depth) const;

    Type type_;
    bool bool_ = false;
    double num_ = 0;
    std::string str_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;  // keep insertion order
};

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------
enum class LogLevel { Debug, Info, Warn, Error };

void log_set_level(LogLevel level);
void log(LogLevel level, const std::string& msg);

#define LOG_DEBUG(...) ::proto::log(::proto::LogLevel::Debug, __VA_ARGS__)
#define LOG_INFO(...)  ::proto::log(::proto::LogLevel::Info, __VA_ARGS__)
#define LOG_WARN(...)  ::proto::log(::proto::LogLevel::Warn, __VA_ARGS__)
#define LOG_ERROR(...) ::proto::log(::proto::LogLevel::Error, __VA_ARGS__)

// ---------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------
inline int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Misc
// ---------------------------------------------------------------------------
std::string to_lower(std::string_view s);
std::string trim(std::string_view s);
std::vector<std::string> split(std::string_view s, char sep);
bool starts_with(std::string_view s, std::string_view prefix);
std::string replace_all(std::string s, std::string_view from, std::string_view to);

// Base64 (for Anthropic signature / image data if needed).
std::string base64_encode(std::string_view data);
std::vector<unsigned char> base64_decode(std::string_view data);

// Unique id helper.
std::string make_id(const std::string& prefix);

}  // namespace proto
