#pragma once

// What one command-line option is, and the readers that rows of the option table are built from.

#include "core/launch_options.h"
#include "core/types.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace phosphor {

/// The whole text as a decimal unsigned 32-bit integer.
[[nodiscard]] inline std::optional<u32> readU32(std::string_view text) {
    u32 value = 0;
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return value;
}

/// The whole text as a finite number, with the syntax of std::strtof.
[[nodiscard]] inline std::optional<float> readFloat(std::string_view text) {
    const std::string copy(text); // strtof needs the terminator
    char* end = nullptr;
    const float value = std::strtof(copy.c_str(), &end);
    if (copy.empty() || end != copy.c_str() + copy.size() || !std::isfinite(value)) return std::nullopt;
    return value;
}

/// What became of the value of an option.
enum class Read : u8 { Ok, Missing, NotInteger, NotNumber, Rejected };

/// Which failures the row's own refusal text answers.
enum class Reply : u8 {
    Rejected, // a value the option does not take; a missing value or a malformed number gets the common message
    Quoted,   // the same, followed by ", got '<value>'"
    Always,   // every failure
};

/// Reads `value` into the options.  A reader with more than one refusal replaces or completes `refusal`.
using Store = Read (*)(LaunchOptions& out, std::string_view value, int benchCount, std::string& refusal);

struct Option {
    std::string_view name;
    std::string_view value; // placeholder shown by --help; empty: the option takes no value
    std::string_view help;
    Store            store;
    std::string_view refusal{};
    Reply            reply = Reply::Rejected;
};

/// Every option the command line accepts.
[[nodiscard]] std::span<const Option> launchOptionTable();

// Readers.  `Member` is a pointer to the member of LaunchOptions the option writes.

template <auto Member, bool Value = true>
Read flag(LaunchOptions& out, std::string_view, int, std::string&) {
    out.*Member = Value;
    return Read::Ok;
}

template <class T, size_t N>
using Words = std::array<std::pair<std::string_view, T>, N>;

inline constexpr Words<bool, 2> kOnOff{{{"off", false}, {"on", true}}};

template <auto Member, const auto& Table>
Read choice(LaunchOptions& out, std::string_view text, int, std::string&) {
    for (const auto& [word, value] : Table) {
        if (text == word) {
            out.*Member = value;
            return Read::Ok;
        }
    }
    return Read::Rejected;
}

/// A choice whose refusal ends with the accepted words: "a, b or c".
template <auto Member, const auto& Table>
Read listed(LaunchOptions& out, std::string_view text, int benchCount, std::string& refusal) {
    const Read read = choice<Member, Table>(out, text, benchCount, refusal);
    if (read == Read::Ok) return read;
    for (size_t i = 0; i < Table.size(); ++i) {
        if (i != 0) refusal += i + 1 == Table.size() ? " or " : ", ";
        refusal += Table[i].first;
    }
    return read;
}

/// An integer in Min..Max.  A number outside the range stays in the member, next to the refusal.
template <auto Member, u32 Min = 0, u32 Max = ~0u>
Read count(LaunchOptions& out, std::string_view text, int, std::string&) {
    const auto number = readU32(text);
    if (!number) return Read::NotInteger;
    out.*Member = *number;
    return *number >= Min && *number <= Max ? Read::Ok : Read::Rejected;
}

/// An integer in Min..Max; the member is written only with a number in the range.
template <auto Member, u32 Min, u32 Max>
Read checkedCount(LaunchOptions& out, std::string_view text, int, std::string&) {
    const auto number = readU32(text);
    if (!number) return Read::NotInteger;
    if (*number < Min || *number > Max) return Read::Rejected;
    out.*Member = *number;
    return Read::Ok;
}

/// checkedCount whose refusal ends with the number it refuses.
template <auto Member, u32 Min, u32 Max>
Read numbered(LaunchOptions& out, std::string_view text, int benchCount, std::string& refusal) {
    const Read read = checkedCount<Member, Min, Max>(out, text, benchCount, refusal);
    if (read == Read::Rejected) refusal += ", got " + std::to_string(*readU32(text));
    return read;
}

/// A finite number that satisfies Valid.  A number that does not stays in the member, next to the refusal.
template <auto Member, auto Valid>
Read real(LaunchOptions& out, std::string_view text, int, std::string&) {
    const auto number = readFloat(text);
    if (!number) return Read::NotNumber;
    out.*Member = *number;
    return Valid(*number) ? Read::Ok : Read::Rejected;
}

/// A finite number that satisfies Valid; the member is written only with such a number.
template <auto Member, auto Valid>
Read checkedReal(LaunchOptions& out, std::string_view text, int, std::string&) {
    const auto number = readFloat(text);
    if (!number) return Read::NotNumber;
    if (!Valid(*number)) return Read::Rejected;
    out.*Member = *number;
    return Read::Ok;
}

template <auto Member>
Read text(LaunchOptions& out, std::string_view value, int, std::string&) {
    out.*Member = value;
    return Read::Ok;
}

/// A file or directory: not empty, and not the next option.
template <auto Member>
Read path(LaunchOptions& out, std::string_view value, int, std::string&) {
    if (value.empty() || value.starts_with("--")) return Read::Rejected;
    out.*Member = value;
    return Read::Ok;
}

/// A text that Valid knows.
template <auto Member, auto Valid>
Read known(LaunchOptions& out, std::string_view value, int, std::string&) {
    if (!Valid(value)) return Read::Rejected;
    out.*Member = value;
    return Read::Ok;
}

/// A comma-separated list; empty entries are skipped.
template <auto Member>
Read names(LaunchOptions& out, std::string_view value, int, std::string&) {
    auto& list = out.*Member;
    list.clear();
    size_t start = 0;
    while (start <= value.size()) {
        const size_t comma = value.find(',', start);
        const size_t end   = comma == std::string_view::npos ? value.size() : comma;
        if (end > start) list.emplace_back(value.substr(start, end - start));
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return Read::Ok;
}

/// An option that also turns on the post chain, once its value could be read.
template <Store Inner>
Read posting(LaunchOptions& out, std::string_view value, int benchCount, std::string& refusal) {
    const Read read = Inner(out, value, benchCount, refusal);
    if (read == Read::Ok || read == Read::Rejected) out.post = true;
    return read;
}

/// An accepted option that also sets the boolean member Also.
template <auto Also, Store Inner>
Read also(LaunchOptions& out, std::string_view value, int benchCount, std::string& refusal) {
    const Read read = Inner(out, value, benchCount, refusal);
    if (read == Read::Ok) out.*Also = true;
    return read;
}

} // namespace phosphor
