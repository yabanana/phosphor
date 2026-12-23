#pragma once

#include "core/types.h"

#include <string>
#include <vector>

namespace phosphor {

/// Reports the files of a directory tree that changed, by size and modification time. Only regular files with one of the extensions
/// (such as {".metal", ".h"}) count. It stats every one of them: use it on a utility thread, not in the frame.
class FileWatcher {
public:
    /// Records the present files. A directory that is missing or unreadable now counts as empty.
    FileWatcher(std::string directory, std::vector<std::string> extensions);

    /// Sorted paths, relative to the directory, that were added, changed or removed since the previous poll.
    [[nodiscard]] std::vector<std::string> poll();

private:
    struct FileState {
        std::string name;
        u64 size  = 0;
        i64 mtime = 0; // file_time_type ticks
    };

    std::string              directory_;
    std::vector<std::string> extensions_;
    std::vector<FileState>   files_; // sorted by name
};

} // namespace phosphor
