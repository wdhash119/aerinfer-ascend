// proto/json.cpp — minimal JSON parser/serializer + common helpers.
#include "proto/common.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>

namespace proto {

// ---------------------------------------------------------------------------
// Json object access
// ---------------------------------------------------------------------------
const Json& Json::operator[](const std::string& key) const {
    static const Json null_json;
    auto it = std::find_if(obj_.begin(), obj_.end(),
                           [&](const auto& p) { return p.first == key; });
    return it == obj_.end() ? null_json : it->second;
}

Json& Json::operator[](const std::string& key) {
    auto it = std::find_if(obj_.begin(), obj_.end(),
                           [&](const auto& p) { return p.first == key; });
    if (it == obj_.end()) {
        obj_.emplace_back(key, Json());
        return obj_.back().second;
    }
    return it->second;
}

const Json* Json::find(const std::string& key) const {
    auto it = std::find_if(obj_.begin(), obj_.end(),
                           [&](const auto& p) { return p.first == key; });
    return it == obj_.end() ? nullptr : &it->second;
}

std::string Json::get_string(const std::string& key, const std::string& def) const {
    const Json* v = find(key);
    return (v && v->is_string()) ? v->as_string() : def;
}

double Json::get_number(const std::string& key, double def) const {
    const Json* v = find(key);
    return (v && v->is_number()) ? v->as_number() : def;
}

int Json::get_int(const std::string& key, int def) const {
    const Json* v = find(key);
    return (v && v->is_number()) ? v->as_int() : def;
}

bool Json::get_bool(const std::string& key, bool def) const {
    const Json* v = find(key);
    return (v && v->is_bool()) ? v->as_bool() : def;
}

const std::vector<Json>& Json::get_array(const std::string& key) const {
    static const std::vector<Json> empty;
    const Json* v = find(key);
    return (v && v->is_array()) ? v->as_array() : empty;
}

// ---------------------------------------------------------------------------
// Json serialization
// ---------------------------------------------------------------------------
static void dump_string(const std::string& s, std::string& out) {
    out += '"';
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
}

void Json::dump_to(std::string& out, int indent, int depth) const {
    auto pad = [&](int d) {
        if (indent >= 0) {
            out += '\n';
            out.append(static_cast<size_t>(indent * d), ' ');
        }
    };
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += bool_ ? "true" : "false"; break;
        case Type::Number: {
            if (std::floor(num_) == num_ && std::fabs(num_) < 1e15) {
                out += std::to_string(static_cast<long long>(num_));
            } else {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%g", num_);
                out += buf;
            }
            break;
        }
        case Type::String: dump_string(str_, out); break;
        case Type::Array: {
            if (arr_.empty()) { out += "[]"; break; }
            out += '[';
            bool first = true;
            for (const auto& v : arr_) {
                if (!first) out += ',';
                first = false;
                pad(depth + 1);
                v.dump_to(out, indent, depth + 1);
            }
            pad(depth);
            out += ']';
            break;
        }
        case Type::Object: {
            if (obj_.empty()) { out += "{}"; break; }
            out += '{';
            bool first = true;
            for (const auto& [k, v] : obj_) {
                if (!first) out += ',';
                first = false;
                pad(depth + 1);
                dump_string(k, out);
                out += ':';
                if (indent >= 0) out += ' ';
                v.dump_to(out, indent, depth + 1);
            }
            pad(depth);
            out += '}';
            break;
        }
    }
}

std::string Json::dump(int indent) const {
    std::string out;
    dump_to(out, indent, 0);
    return out;
}

// ---------------------------------------------------------------------------
// Json parser
// ---------------------------------------------------------------------------
namespace {

struct Parser {
    const std::string& s;
    size_t i = 0;

    explicit Parser(const std::string& text) : s(text) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
            ++i;
    }
    char peek() {
        ws();
        if (i >= s.size()) throw std::runtime_error("json: unexpected end");
        return s[i];
    }
    char get_raw() {
        if (i >= s.size()) throw std::runtime_error("json: unexpected end");
        return s[i++];
    }
    char get() {
        char c = peek();
        ++i;
        return c;
    }
    void expect(char c) {
        if (get() != c) throw std::runtime_error(std::string("json: expected '") + c + "'");
    }
    bool literal(const char* lit) {
        size_t n = std::strlen(lit);
        if (s.compare(i, n, lit) == 0) { i += n; return true; }
        return false;
    }

    Json parse_value() {
        char c = peek();
        switch (c) {
            case '{': return parse_object();
            case '[': return parse_array();
            case '"': return Json(parse_string());
            case 't': if (literal("true")) return Json(true); break;
            case 'f': if (literal("false")) return Json(false); break;
            case 'n': if (literal("null")) return Json(); break;
            default: return parse_number();
        }
        throw std::runtime_error("json: invalid value");
    }

    Json parse_object() {
        expect('{');
        Json obj = Json::object();
        if (peek() == '}') { ++i; return obj; }
        while (true) {
            std::string key = parse_string();
            expect(':');
            obj[key] = parse_value();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("json: expected ',' or '}'");
        }
        return obj;
    }

    Json parse_array() {
        expect('[');
        Json arr = Json::array();
        if (peek() == ']') { ++i; return arr; }
        while (true) {
            arr.push_back(parse_value());
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("json: expected ',' or ']'");
        }
        return arr;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            char c = get_raw();
            if (c == '"') break;
            if (c == '\\') {
                char e = get_raw();
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (i + 4 > s.size()) throw std::runtime_error("json: bad \\u");
                        unsigned cp = std::stoul(s.substr(i, 4), nullptr, 16);
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() &&
                            s[i] == '\\' && s[i + 1] == 'u') {
                            unsigned lo = std::stoul(s.substr(i + 2, 4), nullptr, 16);
                            i += 6;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        // UTF-8 encode
                        if (cp < 0x80) {
                            out += static_cast<char>(cp);
                        } else if (cp < 0x800) {
                            out += static_cast<char>(0xC0 | (cp >> 6));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else if (cp < 0x10000) {
                            out += static_cast<char>(0xE0 | (cp >> 12));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else {
                            out += static_cast<char>(0xF0 | (cp >> 18));
                            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default: throw std::runtime_error("json: bad escape");
                }
            } else {
                out += c;
            }
        }
        return out;
    }

    Json parse_number() {
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
                                s[i] == '.' || s[i] == 'e' || s[i] == 'E' ||
                                s[i] == '-' || s[i] == '+'))
            ++i;
        if (start == i) throw std::runtime_error("json: invalid number");
        return Json(std::stod(s.substr(start, i - start)));
    }
};

}  // namespace

Json Json::parse(std::string_view text) {
    std::string owned(text);
    Parser p{owned};
    Json v = p.parse_value();
    return v;
}

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------
namespace {
LogLevel g_log_level = LogLevel::Info;
std::mutex g_log_mutex;
}  // namespace

void log_set_level(LogLevel level) { g_log_level = level; }

void log(LogLevel level, const std::string& msg) {
    if (static_cast<int>(level) < static_cast<int>(g_log_level)) return;
    static const char* names[] = {"DEBUG", "INFO", "WARN", "ERROR"};
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::fprintf(stderr, "[%s] %s\n", names[static_cast<int>(level)], msg.c_str());
}

// ---------------------------------------------------------------------------
// Misc helpers
// ---------------------------------------------------------------------------
std::string to_lower(std::string_view s) {
    std::string out(s);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

std::vector<std::string> split(std::string_view s, char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == sep) {
            out.emplace_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string base64_encode(std::string_view data) {
    static const char* tbl =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        uint32_t v = (static_cast<unsigned char>(data[i]) << 16) |
                     (static_cast<unsigned char>(data[i + 1]) << 8) |
                     static_cast<unsigned char>(data[i + 2]);
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];
        out += tbl[v & 63];
        i += 3;
    }
    size_t rem = data.size() - i;
    if (rem == 1) {
        uint32_t v = static_cast<unsigned char>(data[i]) << 16;
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += "==";
    } else if (rem == 2) {
        uint32_t v = (static_cast<unsigned char>(data[i]) << 16) |
                     (static_cast<unsigned char>(data[i + 1]) << 8);
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

std::vector<unsigned char> base64_decode(std::string_view data) {
    auto idx = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<unsigned char> out;
    int buf = 0, bits = 0;
    for (char c : data) {
        if (c == '=' || c == '\n' || c == '\r') continue;
        int v = idx(c);
        if (v < 0) continue;
        buf = (buf << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<unsigned char>((buf >> bits) & 0xFF));
        }
    }
    return out;
}

std::string make_id(const std::string& prefix) {
    static std::mt19937_64 rng(std::random_device{}());
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%s-%016llx", prefix.c_str(),
                  static_cast<unsigned long long>(rng()));
    return buf;
}

}  // namespace proto
