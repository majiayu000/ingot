#pragma once
#include <string>

// Index fields are UTF-8 text. Escape JSON punctuation and all control bytes.
inline std::string task_json_string(const std::string &value) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (char ch : value) {
        const auto byte = static_cast<unsigned char>(ch);
        if (byte < 0x20) {
            result += "\\u00";
            result += hex[byte >> 4];
            result += hex[byte & 15];
        } else {
            if (ch == '"' || ch == '\\') result += '\\';
            result += ch;
        }
    }
    result += '"';
    return result;
}
