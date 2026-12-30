#nullable enable

using System;
using System.Collections.Generic;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Input;
using Windows.System;
using Windows.UI.Core;

namespace LegatoWin.Settings;

/// <summary>
/// Captures a new global keyboard shortcut, validates it against ShortcutWords and IShortcutKeys,
/// and suppresses existing global hotkeys while recording.
/// Ported 1:1 from LegatoMac/Settings/ShortcutRecorder.swift.
/// </summary>
public sealed class ShortcutRecorder
{
    private UIElement? _attachedRoot;
    private DeskModel? _attachedApp;
    private KeyEventHandler? _keyDownHandler;
    private KeyEventHandler? _keyUpHandler;
    private PointerEventHandler? _pointerPressedHandler;

    public ShortcutName? ActiveName { get; private set; }
    public IReadOnlyList<string> HeldCaps { get; private set; } = [];
    public (ShortcutName Name, string Text)? Problem { get; private set; }

    public event Action? Changed;

    public void Start(ShortcutName name, DeskModel app, UIElement? rootElement)
    {
        Stop(app);
        ActiveName = name;
        Problem = null;
        HeldCaps = [];
        app.IsRecordingShortcut = true;

        _attachedApp = app;
        _attachedRoot = rootElement;
        if (_attachedRoot is not null)
        {
            _keyDownHandler = OnPreviewKeyDown;
            _keyUpHandler = OnPreviewKeyUp;
            _pointerPressedHandler = OnPointerPressed;
            _attachedRoot.AddHandler(UIElement.PreviewKeyDownEvent, _keyDownHandler, true);
            _attachedRoot.AddHandler(UIElement.PreviewKeyUpEvent, _keyUpHandler, true);
            _attachedRoot.AddHandler(UIElement.PointerPressedEvent, _pointerPressedHandler, true);
        }

        Changed?.Invoke();
    }

    public void Stop(DeskModel app)
    {
        if (_attachedRoot is not null)
        {
            if (_keyDownHandler is not null) _attachedRoot.RemoveHandler(UIElement.PreviewKeyDownEvent, _keyDownHandler);
            if (_keyUpHandler is not null) _attachedRoot.RemoveHandler(UIElement.PreviewKeyUpEvent, _keyUpHandler);
            if (_pointerPressedHandler is not null) _attachedRoot.RemoveHandler(UIElement.PointerPressedEvent, _pointerPressedHandler);
        }
        _attachedRoot = null;
        _attachedApp = null;
        _keyDownHandler = null;
        _keyUpHandler = null;
        _pointerPressedHandler = null;

        bool wasActive = ActiveName is not null || HeldCaps.Count > 0;
        ActiveName = null;
        HeldCaps = [];
        if (app.IsRecordingShortcut)
        {
            app.IsRecordingShortcut = false;
        }
        if (wasActive)
        {
            Changed?.Invoke();
        }
    }

    public void Clear(ShortcutName name, DeskModel app)
    {
        Problem = null;
        app.Desk.Shortcuts.Set(null, name);
        app.Store.Update(s => s with
        {
            Desk = s.Desk with { Shortcuts = s.Desk.Shortcuts.With(name, null) },
        });
        ClearProblemFor(app, name);
        Changed?.Invoke();
    }

    public void ResetToStandard(ShortcutName name, DeskModel app)
    {
        KeyShortcut standard = Shortcuts.Standard(name);
        ActiveName = name;
        Take(standard, app);
    }

    public void Take(KeyShortcut keys, DeskModel app)
    {
        if (ActiveName is not { } name) return;

        // Escape alone cancels recording
        if (keys.KeyCode == (uint)VirtualKey.Escape && keys.Modifiers == 0)
        {
            Stop(app);
            return;
        }

        if (ShortcutWords.Problem(keys, name, app.Settings.Desk.Shortcuts) is { } validationError)
        {
            Problem = (name, validationError);
            Changed?.Invoke();
            return;
        }

        // Test registration directly with Windows RegisterHotKey (unsuppress temporarily so conflicts are detected)
        bool wasSuppressed = app.IsRecordingShortcut;
        if (wasSuppressed)
        {
            app.Desk.Shortcuts.Suppress(false);
        }

        ShortcutProblem? regProblem = app.Desk.Shortcuts.Set(keys, name);
        if (regProblem is not null)
        {
            if (wasSuppressed)
            {
                app.Desk.Shortcuts.Suppress(true);
            }
            Problem = (name, regProblem.Words(keys.Display()));
            Changed?.Invoke();
            return;
        }

        Problem = null;
        app.Store.Update(s => s with
        {
            Desk = s.Desk with { Shortcuts = s.Desk.Shortcuts.With(name, keys) },
        });
        ClearProblemFor(app, name);
        Stop(app);
    }

    private void OnPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (ActiveName is null || _attachedApp is null) return;
        if (e.KeyStatus.WasKeyDown)
        {
            e.Handled = true;
            return;
        }

        e.Handled = true;
        KeyModifiers mods = ReadCurrentModifiers();

        if (IsModifierKey(e.Key))
        {
            HeldCaps = FormatModifierCaps(mods);
            Changed?.Invoke();
            return;
        }

        if (e.Key == VirtualKey.Escape && mods == KeyModifiers.None)
        {
            Stop(_attachedApp);
            return;
        }

        var candidate = new KeyShortcut((uint)e.Key, (uint)mods);
        Take(candidate, _attachedApp);
    }

    private void OnPreviewKeyUp(object sender, KeyRoutedEventArgs e)
    {
        if (ActiveName is null) return;
        if (IsModifierKey(e.Key))
        {
            HeldCaps = FormatModifierCaps(ReadCurrentModifiers());
            Changed?.Invoke();
        }
    }

    private void OnPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        // Clicking outside stops recording on next tick so the shortcut button itself can toggle cleanly.
        if (ActiveName is not { } was || _attachedApp is not { } app) return;
        var root = _attachedRoot;
        root?.DispatcherQueue?.TryEnqueue(() =>
        {
            if (ActiveName == was)
            {
                Stop(app);
            }
        });
    }

    private static void ClearProblemFor(DeskModel app, ShortcutName name)
    {
        if (!app.ShortcutProblems.ContainsKey(name)) return;
        var next = new Dictionary<ShortcutName, ShortcutProblem>(app.ShortcutProblems);
        next.Remove(name);
        app.SetShortcutProblems(next);
    }

    private static bool IsModifierKey(VirtualKey key) => key is
        VirtualKey.Control or VirtualKey.LeftControl or VirtualKey.RightControl or
        VirtualKey.Menu or VirtualKey.LeftMenu or VirtualKey.RightMenu or
        VirtualKey.Shift or VirtualKey.LeftShift or VirtualKey.RightShift or
        VirtualKey.LeftWindows or VirtualKey.RightWindows;

    private static KeyModifiers ReadCurrentModifiers()
    {
        KeyModifiers mods = KeyModifiers.None;
        if (IsDown(VirtualKey.Control) || IsDown(VirtualKey.LeftControl) || IsDown(VirtualKey.RightControl))
            mods |= KeyModifiers.Control;
        if (IsDown(VirtualKey.Menu) || IsDown(VirtualKey.LeftMenu) || IsDown(VirtualKey.RightMenu))
            mods |= KeyModifiers.Alt;
        if (IsDown(VirtualKey.Shift) || IsDown(VirtualKey.LeftShift) || IsDown(VirtualKey.RightShift))
            mods |= KeyModifiers.Shift;
        if (IsDown(VirtualKey.LeftWindows) || IsDown(VirtualKey.RightWindows))
            mods |= KeyModifiers.Win;
        return mods;
    }

    private static bool IsDown(VirtualKey key)
    {
        CoreVirtualKeyStates state = InputKeyboardSource.GetKeyStateForCurrentThread(key);
        return (state & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
    }

    private static IReadOnlyList<string> FormatModifierCaps(KeyModifiers mods)
    {
        var list = new List<string>(4);
        if ((mods & KeyModifiers.Control) != 0) list.Add("Ctrl");
        if ((mods & KeyModifiers.Alt) != 0) list.Add("Alt");
        if ((mods & KeyModifiers.Shift) != 0) list.Add("Shift");
        if ((mods & KeyModifiers.Win) != 0) list.Add("Win");
        return list;
    }
}
