#pragma once

// What one command-line option is, and the readers that rows of the option table are built from.

#include "core/types.h"
#include "options/launch_options.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

/// Every field of a separated list, or none when one of them cannot be read.
template <class Field>
[[nodiscard]] std::vector<Field> readList(std::string_view text, char separator, std::optional<Field> (*readField)(std::string_view)) {
    std::vector<Field> list;
    while (true) {
        const size_t end   = text.find(separator);
        const auto   field = readField(text.substr(0, end));
        if (!field) return {};
        list.push_back(*field);
        if (end == std::string_view::npos) return list;
        text.remove_prefix(end + 1);
    }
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
using Store = Read (*)(LaunchOptions& out, std::string_view value, std::string& refusal);

/// What an option asks for when it is written, whatever its value.
enum class Needs : u8 {
    Nothing,
    Post,       // the post chain, which it turns on
    RayTracing, // --rt on, or the option is refused
};

struct Option {
    std::string_view name;
    std::string_view value; // placeholder shown by --help; empty: the option takes no value
    std::string_view help;
    Store            store;
    std::string_view refusal{};
    Reply            reply = Reply::Rejected;
    Needs            needs = Needs::Nothing;
};

/// The options of a command line, in the order they were written.
using GivenOptions = std::vector<const Option*>;

[[nodiscard]] inline bool isGiven(const GivenOptions& given, std::string_view name) {
    return std::ranges::find(given, name, &Option::name) != given.end();
}

/// Every option the command line accepts.
[[nodiscard]] std::span<const Option> launchOptionTable();

// Readers.  `Member` is what the option writes: a pointer to a member of LaunchOptions, or a function that returns the field.

template <auto Member, bool Value = true>
Read flag(LaunchOptions& out, std::string_view, std::string&) {
    std::invoke(Member, out) = Value;
    return Read::Ok;
}

template <class T, size_t N>
using Words = std::array<std::pair<std::string_view, T>, N>;

/// The word that selects a value, which the table must hold.
template <class T, size_t N>
[[nodiscard]] const char* nameOf(const Words<T, N>& table, T value) {
    const auto found = std::ranges::find(table, value, &std::pair<std::string_view, T>::second);
    assert(found != table.end());
    return found->first.data();
}

inline constexpr Words<bool, 2> kOnOff{{{"on", true}, {"off", false}}};

template <auto Member, const auto& Table>
Read choice(LaunchOptions& out, std::string_view text, std::string&) {
    for (const auto& [word, value] : Table) {
        if (text == word) {
            std::invoke(Member, out) = value;
            return Read::Ok;
        }
    }
    return Read::Rejected;
}

/// A choice whose refusal ends with the accepted words: "a, b or c".
template <auto Member, const auto& Table>
Read listed(LaunchOptions& out, std::string_view text, std::string& refusal) {
    const Read read = choice<Member, Table>(out, text, refusal);
    if (read == Read::Ok) return read;
    for (size_t i = 0; i < Table.size(); ++i) {
        if (i != 0) refusal += i + 1 == Table.size() ? " or " : ", ";
        refusal += Table[i].first;
    }
    return read;
}

/// An integer in Min..Max; the member is written only with a number in the range.
template <auto Member, u32 Min = 0, u32 Max = ~0u>
Read count(LaunchOptions& out, std::string_view text, std::string&) {
    const auto number = readU32(text);
    if (!number) return Read::NotInteger;
    if (*number < Min || *number > Max) return Read::Rejected;
    std::invoke(Member, out) = *number;
    return Read::Ok;
}

/// count whose refusal ends with the number it refuses.
template <auto Member, u32 Min, u32 Max>
Read numbered(LaunchOptions& out, std::string_view text, std::string& refusal) {
    const Read read = count<Member, Min, Max>(out, text, refusal);
    if (read == Read::Rejected) refusal += ", got " + std::to_string(*readU32(text));
    return read;
}

/// A finite number that satisfies Valid; the member is written only with such a number.
template <auto Member, auto Valid>
Read real(LaunchOptions& out, std::string_view text, std::string&) {
    const auto number = readFloat(text);
    if (!number) return Read::NotNumber;
    if (!Valid(*number)) return Read::Rejected;
    std::invoke(Member, out) = *number;
    return Read::Ok;
}

template <auto Member>
Read text(LaunchOptions& out, std::string_view value, std::string&) {
    std::invoke(Member, out) = value;
    return Read::Ok;
}

/// A file or directory: not empty, and not the next option.
template <auto Member>
Read path(LaunchOptions& out, std::string_view value, std::string&) {
    if (value.empty() || value.starts_with("--")) return Read::Rejected;
    std::invoke(Member, out) = value;
    return Read::Ok;
}

/// A text that Valid knows.
template <auto Member, auto Valid>
Read known(LaunchOptions& out, std::string_view value, std::string&) {
    if (!Valid(value)) return Read::Rejected;
    std::invoke(Member, out) = value;
    return Read::Ok;
}

/// A comma-separated list; empty entries are skipped.
template <auto Member>
Read names(LaunchOptions& out, std::string_view value, std::string&) {
    std::invoke(Member, out) = readList(value, ',', +[](std::string_view name) { return std::optional<std::string>(name); });
    std::erase(std::invoke(Member, out), "");
    return Read::Ok;
}

} // namespace phosphor
