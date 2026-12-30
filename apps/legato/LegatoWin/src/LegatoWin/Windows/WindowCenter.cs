using LegatoWin.AppState;
using LegatoWin.Settings;
using LegatoWin.Setup;
using Microsoft.UI.Xaml;
using WinRT.Interop;

namespace LegatoWin.Windows;

/// <summary>Manages singleton normal desktop windows (Settings and Setup).</summary>
public sealed class WindowCenter
{
    private SettingsWindow? _settings;
    private SetupWindow? _setup;

    public bool IsOwnWindow(nint hwnd)
    {
        if (hwnd == 0) return false;
        if (_settings is not null && WindowNative.GetWindowHandle(_settings) == hwnd) return true;
        if (_setup is not null && WindowNative.GetWindowHandle(_setup) == hwnd) return true;
        return false;
    }

    public bool BringForward()
    {
        if (_setup is not null)
        {
            _setup.Activate();
            return true;
        }
        if (_settings is not null)
        {
            _settings.Activate();
            return true;
        }
        return false;
    }

    public void ShowSettings(DeskModel app, SettingsPage? page = null)
    {
        if (page is { } target) app.SettingsPage = target;
        if (_settings is null)
        {
            _settings = new SettingsWindow(app);
            _settings.Closed += (_, _) => _settings = null;
        }
        _settings.Activate();
    }

    public void ShowSetup(DeskModel app)
    {
        if (_setup is null)
        {
            _setup = new SetupWindow(app);
            _setup.Closed += (_, _) => _setup = null;
        }
        _setup.Activate();
    }

    public bool CanQuit()
    {
        if (_settings is null) return true;
        return !_settings.HasUnsavedDraft;
    }

    public void CloseAll()
    {
        try { _setup?.Close(); } catch { }
        try { _settings?.Close(); } catch { }
        _setup = null;
        _settings = null;
    }
}
