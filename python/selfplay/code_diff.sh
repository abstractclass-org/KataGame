#!/bin/bash -eu
# Writes the uncommitted changes of a repository to standard output, for the archive of a start: what
# `git diff --no-color` writes, without a read of the files that did not change.
# Our checkouts are on a Windows drive, and their index is of Windows' git. Its change times and file numbers are not
# those that WSL sees, so a plain diff reads every file again over /mnt/f, for minutes under load. With these settings
# git compares only a file's size and its time in whole seconds, and reads a file where they differ. The output is the
# plain diff's, but for two cases:
#   - a file of the same size whose time was put back to the noted second: its change is missed;
#   - a file that Windows' git committed with CRLF on disk and LF in the index (core.autocrlf): it is no change here, as
#     for Windows' git. WSL's plain diff gives every line of it.
# The call writes no index: a plain diff from WSL puts WSL's times into the index that Windows' git uses.
# diff.autoRefreshIndex stops that for the repository, and GIT_OPTIONAL_LOCKS for its submodule (git status there).
# Usage: code_diff.sh REPOSITORY [HEAD | OPTION OF GIT DIFF...]
#   (with HEAD the staged changes too; without it, as git diff, only what is not staged)
{
DIR="$1"; shift
GIT_OPTIONAL_LOCKS=0 exec git -C "$DIR" -c core.checkStat=minimal -c core.trustctime=false \
    -c diff.autoRefreshIndex=false diff --no-color "$@"
}
