# F16 test registrations

One `<ticket-or-component>.cmake` file per F16 ticket or B0 component, included in name order by `tests/CMakeLists.txt`
(layout rule of `.scratch/f16/b0-spec.md` §6.2). Python tests use `${PYTHON3_EXECUTABLE}` (found in `tests/CMakeLists.txt`)
and guard on it; nothing here may start a GPU process.
