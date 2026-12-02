#include "dialog.hpp"

#import <Cocoa/Cocoa.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

namespace depth_refocus {

void initializeGui() {
    @autoreleasepool {
        // HighGUI pumps events itself, so NSApplication.run never completes AppKit launch for it.
        static bool initialized = false;
        if (!initialized) {
            if (![NSRunningApplication currentApplication].finishedLaunching) [NSApp finishLaunching];
            initialized = true;
        }
        if (@available(macOS 14.0, *)) [NSApp activate];
        else [NSApp activateIgnoringOtherApps:YES];
    }
}

std::optional<std::string> chooseImage() {
    @autoreleasepool {
        NSOpenPanel* panel = [NSOpenPanel openPanel];
        panel.title = @"Open an image to refocus";
        panel.prompt = @"Open Image";
        panel.canChooseFiles = YES;
        panel.canChooseDirectories = NO;
        panel.allowsMultipleSelection = NO;
        // Use the current type API rather than deprecated filename-extension filters.
        panel.allowedContentTypes = @[UTTypeImage];
        if ([panel runModal] != NSModalResponseOK) return std::nullopt;
        const char* path = panel.URL.path.UTF8String;
        return path ? std::optional<std::string>(path) : std::nullopt;
    }
}

void showError(const std::string& message) {
    @autoreleasepool {
        NSAlert* alert = [[[NSAlert alloc] init] autorelease];
        alert.alertStyle = NSAlertStyleWarning;
        alert.messageText = @"Could not open image";
        alert.informativeText = [NSString stringWithUTF8String:message.c_str()];
        [alert addButtonWithTitle:@"OK"];
        [alert runModal];
    }
}

}  // namespace depth_refocus
