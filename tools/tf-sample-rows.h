#pragma once

#include <charconv>
#include <ios>
#include <map>
#include <string_view>

// The Python scorers label .f32 rows in manifest order, not decode order.
inline bool tf_sample_rows(std::string_view field, int prediction_count,
                           std::map<int, std::streamoff> & rows) {
    rows.clear();
    if (!field.empty() && field.back() == '\r') field.remove_suffix(1);
    if (field.empty()) return true; // scores only
    for (;;) {
        auto comma = field.find(',');
        auto item = field.substr(0, comma);
        constexpr std::string_view whitespace = " \t\r\v\f";
        auto first = item.find_first_not_of(whitespace);
        if (first == std::string_view::npos) return false;
        item = item.substr(first, item.find_last_not_of(whitespace) - first + 1);
        if (item.front() == '+') item.remove_prefix(1);
        if (item.empty() || item.front() < '0' || item.front() > '9') return false;
        int pos = 0;
        auto parsed = std::from_chars(item.data(), item.data() + item.size(), pos);
        if (parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size() ||
            pos < 0 || pos >= prediction_count ||
            !rows.emplace(pos, static_cast<std::streamoff>(rows.size())).second) return false;
        if (comma == std::string_view::npos) return true;
        field.remove_prefix(comma + 1);
    }
}
