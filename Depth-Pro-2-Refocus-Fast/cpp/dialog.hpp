#pragma once

#include <optional>
#include <string>

#ifndef __APPLE__
#include <iostream>
#endif

namespace depth_refocus {

#ifdef __APPLE__
// Complete AppKit startup after HighGUI creates its NSApplication and window.
void initializeGui();
// Native dialogs exchange UTF-8 paths; cancellation is distinct from an error.
std::optional<std::string> chooseImage();
void showError(const std::string& message);
#else
inline void initializeGui() {}
// The headless CLI remains portable without adding a second GUI dependency.
inline std::optional<std::string> chooseImage() {
    std::cerr << "Open Image is available on macOS; start the app with --input IMAGE on this platform.\n";
    return std::nullopt;
}
inline void showError(const std::string& message) { std::cerr << "Error: " << message << '\n'; }
#endif

}  // namespace depth_refocus
