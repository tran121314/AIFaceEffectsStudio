import SwiftUI

public struct MainTabView: View {
    @StateObject private var appState = StudioAppState()

    public init() {}

    public var body: some View {
        TabView {
            LiveStudioView(appState: appState)
                .tabItem {
                    Label("Live Studio", systemImage: "camera.filters")
                }

            PhotoVideoLabView(appState: appState)
                .tabItem {
                    Label("Photo & Video", systemImage: "photo.on.rectangle.angled")
                }

            AvatarStudioView(appState: appState)
                .tabItem {
                    Label("Avatar Studio", systemImage: "theatermasks.fill")
                }

            SettingsView(appState: appState)
                .tabItem {
                    Label("Settings", systemImage: "slider.horizontal.3")
                }
        }
        .preferredColorScheme(.dark)
        .tint(.cyan)
    }
}
