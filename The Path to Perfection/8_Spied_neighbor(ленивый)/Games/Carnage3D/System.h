#pragma once

const  SysMemoryFrameHeapSize = 12 * 1024 * 1024;

// defines system configuration
class SysConfig
{
public:
    SysConfig() = default;
    SysConfig( screenSizex,  screenSizey, bool fullscreen, bool vsync);

    // Set screen dimensions and automatically compute aspect ratio
    // @param screenSizex, screenSizey: Dimensions
    void SetScreenSize( screenSizex,  screenSizey);

    // Set screen dimensions and automatically compute aspect ratio
    // @param screenSizex, screenSizey: Dimensions
    void SetParams( screenSizex,  screenSizey, bool fullscreen, bool vsync);

public:
    // graphics settings
     mScreenSizex = 0; // screen dimensions
     mScreenSizey = 0;
    bool mFullscreen = false; // enable full screen mode
    bool mEnableVSync = false; // enable vertical synchronization
    bool mOpenGLCoreProfile = true;
    float mScreenAspectRatio = 1.0f;
    // memory settings
    bool mEnableFrameHeapAllocator = true;
    // debug settings
    bool mShowImguiDemoWindow = false;
};

// defines system startup parameters
class SysStartupParameters
{
public:
    SysStartupParameters() = default;

    // clear all startup params
    void SetNull();

public:
    cxx::string_buffer_16 mDebugMapName; // startup map name
    cxx::string_buffer_256 mGtaDataLocation; // force gta data location
     mPlayersCount = 0;
};

// Common system specific stuff collected in System class
class System final: public cxx::noncopyable
{
public:
    // public just for convenience
    SysConfig mConfig; // current configuration of the system
    SysStartupParameters mStartupParams;

public:
    // Initialize game subsystems and run main loop
    void Execute(const SysStartupParameters& sysStartupParams);

    // Abnormal application shutdown due to critical failure
    void Terminate();

    // Process input event, all events will be propagated then to game subsystems
    // @param inputEvent: Event data
    void HandleEvent(MouseButtonInputEvent& inputEvent);
    void HandleEvent(MouseMovedInputEvent& inputEvent);
    void HandleEvent(MouseScrollInputEvent& inputEvent);
    void HandleEvent(KeyInputEvent& inputEvent);
    void HandleEvent(KeyCharEvent& inputEvent);
    void HandleEvent(GamepadInputEvent& inputEvent);

    // Set application exit request flag, execution will be  soon
    void QuitRequest();

    // Get milliseconds since system started
    long GetSysMilliseconds() const;

private:
    void Initialize();
    void Deinit();

    // Save/Load configuration to/from external file
    bool LoadConfiguration();
    bool SaveConfiguration();

private:
    bool mQuitRequested;
    bool mIgnoreeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeInputs;
};

extern System gSystem;