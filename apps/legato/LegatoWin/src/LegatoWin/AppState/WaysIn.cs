using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.Menu;
using LegatoWin.Panel;
using LegatoWin.Pill;
using LegatoWin.Screen;
using LegatoWin.Windows;
using Microsoft.UI.Dispatching;

namespace LegatoWin.AppState;

/// <summary>
/// Connects all Windows entry points (Tray icon, Global Hotkeys, Selection Watcher, Double Ctrl+C,
/// Setup Sandbox, Screen OCR) with the Pill, Panel, Screen Overlay, and Copied Note toast.
/// </summary>
public sealed class WaysIn : IDisposable
{
    private static readonly TimeSpan HandBackDelay = TimeSpan.FromMilliseconds(60);

    public DeskModel App { get; }
    private readonly WindowCenter _windows;
    private readonly DispatcherQueue _dispatcher;
    private readonly PillController _pill;
    private readonly PanelController _panel;
    private readonly ScreenOverlayController _overlay;
    private readonly CopiedNoteWindow _copied;
    private readonly TrayIconController _tray;
    private readonly LatestWay _picked = new();

    private Shortcuts? _lastShortcuts;
    private bool _lastRecording;
    private bool _isWatching;
    private int _reads;
    private bool _disposed;

    public event Action? QuitRequested;

    public WaysIn(DeskModel app, WindowCenter windows, DispatcherQueue dispatcher)
    {
        App = app;
        _windows = windows;
        _dispatcher = dispatcher;

        _pill = new PillController(app);
        _panel = new PanelController(app);
        _overlay = new ScreenOverlayController(app);
        _copied = new CopiedNoteWindow();
        _tray = new TrayIconController();

        _pill.OnPick = (text, pick) => OpenFromPill(text, pick);
        _panel.OnClose = () => _tray.PanelClosed();
        _panel.OnOutsideClickDismiss = () => _tray.NotifyPanelDismissedByOutsideClick();
        _panel.IsPointOnTrayIcon = (x, y) => _tray.IsPhysicalPointInTrayIcon(x, y);
        _panel.Model.OnReadScreen = () => ReadScreen();
        _panel.Model.OnReadAgain = () => OpenSelection();
        _panel.Model.StateChanged += () => OnUi(FollowSettings);

        _tray.ShowUpdateItem = App.HasUpdater;

        App.StateChanged += () => OnUi(FollowSettings);
        App.OwnSelectionChanged += text => OnUi(() => OfferOwn(text));
        App.ShowSettingsRequested += page => OnUi(() => _windows.ShowSettings(App, page));
        App.ShowSetupRequested += () => OnUi(() => _windows.ShowSetup(App));
        App.ScreenCaptureRequested += () => OnUi(ReadScreen);

        App.Desk.Selection.IsOwnWindowFocused = IsOwnWindowFocused;
    }

    public void Start()
    {
        _tray.OpenAtAnchorRequested += (_, anchor) => OnUi(() =>
        {
            if (_panel.IsPinned) _panel.Focus();
            else
            {
                _panel.Show(PanelStart.Empty(), PanelPlacement.Mark(anchor));
                _tray.PanelOpened();
            }
        });
        _tray.ClosePanelRequested += (_, _) => OnUi(() =>
        {
            if (_panel.IsPinned) _tray.PanelClosed();
            else _panel.Close();
        });
        _tray.OpenRequested += (_, _) => OnUi(Open);
        _tray.ReadScreenRequested += (_, _) => OnUi(ReadScreen);
        _tray.SettingsRequested += (_, _) => OnUi(() => _windows.ShowSettings(App));
        _tray.UpdateRequested += (_, _) => OnUi(() => App.RequestCheckUpdates());
        _tray.QuitRequested += (_, _) => OnUi(() => QuitRequested?.Invoke());

        App.Desk.Shortcuts.HotkeyPressed += name => OnUi(() =>
        {
            if (name == ShortcutName.Open) OpenSelection();
            else if (name == ShortcutName.ScreenText) ReadScreen();
        });

        App.Desk.SelectionWatcher.SelectionDetected += text =>
        {
            long gen = App.Desk.SelectionWatcher.ReadGeneration;
            OnUi(() =>
            {
                if (App.Desk.SelectionWatcher.ReadGeneration != gen) return;
                if (App.Desk.Selection.IsExcluded(text.Source.Id)) return;
                if (_panel.IsPinned)
                    _panel.Show(PanelStart.FromText(text), PanelPlacement.Pointer(), takesKeys: false);
                else if (App.Settings.Desk.ShowsPill)
                    ShowPill(text);
            });
        };
        App.Desk.SelectionWatcher.SelectionDismissed += () => OnUi(() => _pill.Close());

        App.Desk.DoubleCopyWatcher.DoubleCopyDetected += text => OnUi(() =>
        {
            if (App.Desk.Selection.IsExcluded(text.Source.Id)) return;
            OpenGiven(text);
        });
        App.Desk.DoubleCopyWatcher.IsEnabled = App.Settings.Desk.OpensOnDoubleCopy;
        App.Desk.DoubleCopyWatcher.Start();

        FollowSettings();
    }

    /// <summary>Opens Legato directly (tray icon, relaunch, or first run).</summary>
    public void Open()
    {
        if (_panel.IsPinned)
        {
            _panel.Focus();
            return;
        }
        if (_windows.BringForward()) return;
        if (!App.Settings.Desk.FinishedSetup)
        {
            _windows.ShowSetup(App);
            return;
        }
        OpenEmptyPanel();
    }

    public void OpenEmptyPanel()
    {
        _panel.Show(PanelStart.Empty(), ByMark());
        _tray.PanelOpened();
    }

    public void ShowDemo(string? surface)
    {
        switch (surface?.Trim().ToLowerInvariant())
        {
            case "settings":
                _windows.ShowSettings(App);
                break;
            case "setup":
                _windows.ShowSetup(App);
                break;
            default:
                _panel.Show(
                    PanelStart.FromText(new DeskText(
                        Text: "Bring a warm coat, because the wind on the upper deck is strong.",
                        Source: new SourceApp("demo", "Notes", "", 0, 0),
                        SelectionRect: null,
                        Pointer: DeskPanelWindow.GetCursorPositionDip(),
                        IsEditable: true,
                        IsWeb: false,
                        NeedsCompletion: false,
                        SelectionId: null)),
                    PanelPlacement.Middle());
                break;
        }
    }

    private void OfferOwn(DeskText? text)
    {
        if (text is null)
        {
            _pill.Close();
            return;
        }
        if (App.Settings.Desk.ShowsPill) ShowPill(text);
    }

    private void ShowPill(DeskText text)
    {
        _picked.Begin();
        _pill.Offer(text);
    }

    private PanelPlacement ByMark() =>
        _tray.TryGetTrayAnchorDip(out var anchor) ? PanelPlacement.Mark(anchor) : PanelPlacement.Middle();

    private static PanelPlacement ByFrame(RectF? frame) =>
        frame is { } rect ? PanelPlacement.Beside(rect) : PanelPlacement.Pointer();

    private void FollowSettings()
    {
        if (_disposed) return;

        var desk = App.Settings.Desk;
        var isRecording = App.IsRecordingShortcut;
        var isPinned = _panel.IsPinned;

        _tray.ShowUpdateItem = App.HasUpdater;
        _tray.UpdateState = App.UpdateState;

        // Sync excluded apps atomically
        App.Desk.Selection.SetExcluded(desk.ExcludedApps.Select(a => a.Id));

        // Sync global hotkeys
        if (!Equals(_lastShortcuts, desk.Shortcuts) || _lastRecording != isRecording)
        {
            _lastShortcuts = desk.Shortcuts;
            _lastRecording = isRecording;
            ApplyShortcuts(isRecording ? new Shortcuts(null, null) : desk.Shortcuts);
        }

        // Sync selection watcher
        var wantsWatch = desk.ShowsPill || isPinned;
        if (wantsWatch != _isWatching)
        {
            _isWatching = wantsWatch;
            if (wantsWatch) App.Desk.SelectionWatcher.Start(App.Desk.Selection);
            else App.Desk.SelectionWatcher.Stop();
        }
        if (!desk.ShowsPill) _pill.Close();

        // Update double-copy trigger mode while keeping watcher running for 120s single-copy fallback
        App.Desk.DoubleCopyWatcher.IsEnabled = desk.OpensOnDoubleCopy;
    }

    private void ApplyShortcuts(Shortcuts shortcuts)
    {
        App.Desk.Shortcuts.ClearAll();
        var problems = new Dictionary<ShortcutName, ShortcutProblem>();

        if (shortcuts.Open is { } openKeys)
        {
            var err = App.Desk.Shortcuts.Set(openKeys, ShortcutName.Open);
            if (err is not null) problems[ShortcutName.Open] = err;
        }
        if (shortcuts.ScreenText is { } screenKeys)
        {
            var err = App.Desk.Shortcuts.Set(screenKeys, ShortcutName.ScreenText);
            if (err is not null) problems[ShortcutName.ScreenText] = err;
        }
        App.SetShortcutProblems(problems);
    }

    private void OpenFromPill(DeskText text, PillPick pick)
    {
        if (App.Desk.Selection.IsExcluded(text.Source.Id))
        {
            _pill.Close();
            return;
        }
        _reads++;
        _ = Task.Run(async () =>
        {
            try
            {
                await _picked.OpenAsync(
                    read: async () =>
                    {
                        if (pick.LabelFrame is null)
                            await Task.Delay(HandBackDelay);
                        try
                        {
                            var completed = await App.Desk.Selection.CompleteAsync(text);
                            return PanelStart.FromText(completed, pick.Choice.Id);
                        }
                        catch (SelectionProblemException ex)
                        {
                            return StartAfter(ex.Problem);
                        }
                    },
                    show: start => OnUi(() =>
                    {
                        if (App.Desk.Selection.IsExcluded(text.Source.Id))
                        {
                            _pill.Close();
                            return;
                        }
                        _panel.Show(start, PanelPlacement.FromPill(pick, text.SelectionRect));
                        _pill.HandOver();
                    }));
            }
            finally
            {
                OnUi(() => _reads = Math.Max(0, _reads - 1));
            }
        });
    }

    private void OpenSelection()
    {
        if (_overlay.IsOpen || _reads > 0) return;
        _reads++;
        var hadMenu = MenuCenter.Shared.IsOpen;
        _pill.Close();

        _ = Task.Run(async () =>
        {
            try
            {
                var gaveKeys = false;
                var tcs = new TaskCompletionSource<bool>();
                OnUi(() =>
                {
                    if (hadMenu) MenuCenter.Shared.Close(givesBack: true);
                    tcs.TrySetResult(_panel.GiveUpKeys());
                });
                gaveKeys = await tcs.Task;

                if (gaveKeys || hadMenu)
                    await Task.Delay(HandBackDelay);

                try
                {
                    DeskText text;
                    if (App.OwnSelection is { } own &&
                        own.Source.WindowHandle != 0 &&
                        GetForegroundWindow() == own.Source.WindowHandle)
                        text = own;
                    else
                        text = await App.Desk.Selection.ReadAsync(isAsked: true);

                    OnUi(() => _panel.Show(PanelStart.FromText(text), ByFrame(text.SelectionRect)));
                }
                catch (SelectionProblemException ex)
                {
                    OnUi(() => _panel.Show(StartAfter(ex.Problem), PanelPlacement.Pointer()));
                }
            }
            finally
            {
                OnUi(() => _reads = Math.Max(0, _reads - 1));
            }
        });
    }

    private void ReadScreen()
    {
        if (_overlay.IsOpen) return;
        _picked.Begin();
        _pill.Close();
        if (!_panel.IsPinned) _panel.Close();

        _overlay.Start(
            onDone: (capture, rect) => OnUi(() => TakePicture(capture, rect)),
            onFailed: problem => OnUi(() => _panel.Show(PanelStart.FromNotice(PanelNotice.FromPicture(problem)), PanelPlacement.Pointer())));
    }

    private void TakePicture(ScreenCaptureResult capture, RectF placeDip)
    {
        if (!App.Settings.Desk.CopiesScreenText)
        {
            _panel.Show(PanelStart.FromPicture(capture), PanelPlacement.Beside(placeDip));
            return;
        }

        var seqBefore = GetClipboardSequenceNumber();
        _ = Task.Run(async () =>
        {
            try
            {
                var text = await App.Desk.ScreenText.RecognizeAsync(capture);
                if (string.IsNullOrWhiteSpace(text))
                {
                    OnUi(() => _panel.Show(
                        PanelStart.FromNotice(PanelNotice.FromPicture(PictureProblemKind.NoText)),
                        PanelPlacement.Beside(placeDip)));
                    return;
                }

                // Atomically write text only if clipboard has not changed since OCR began;
                // otherwise preserve the user's clipboard and show the unsent text in the panel.
                bool copied;
                try
                {
                    copied = App.Desk.Selection.TryWriteTextIfUnchanged(text, seqBefore);
                }
                catch
                {
                    copied = false;
                }

                if (!copied)
                {
                    var center = new PointF(placeDip.MidX, placeDip.MidY);
                    var unsent = new DeskText(text, new SourceApp("screen", "Screen", "", 0, 0), placeDip, center, false, false, false, SelectionId: null, Way: DeskTextWay.Picture);
                    OnUi(() => _panel.Show(PanelStart.Unsent(unsent), PanelPlacement.Beside(placeDip)));
                    return;
                }

                OnUi(() => _copied.Show(placeDip));
            }
            catch (PictureProblemException ex)
            {
                OnUi(() => _panel.Show(
                    PanelStart.FromNotice(PanelNotice.FromPicture(ex.Kind)),
                    PanelPlacement.Beside(placeDip)));
            }
            catch
            {
                OnUi(() => _panel.Show(
                    PanelStart.FromNotice(PanelNotice.FromPicture(PictureProblemKind.Failed)),
                    PanelPlacement.Beside(placeDip)));
            }
        });
    }

    public void OpenGiven(DeskText given)
    {
        _picked.Begin();
        _pill.Close();
        if (given.Text.Length > DeskLimits.Characters)
        {
            _panel.Show(PanelStart.FromNotice(PanelNotice.FromSelection(SelectionProblem.TooLong())), PanelPlacement.Pointer());
            return;
        }

        _ = Task.Run(async () =>
        {
            var placed = await App.Desk.Selection.PlaceAsync(given);
            OnUi(() => _panel.Show(PanelStart.FromText(placed), ByFrame(placed.SelectionRect)));
        });
    }

    private static PanelStart StartAfter(SelectionProblem problem) =>
        problem.Kind == SelectionProblemKind.NothingSelected
            ? PanelStart.Empty(problem)
            : PanelStart.FromNotice(PanelNotice.FromSelection(problem));

    private bool IsOwnWindowFocused()
    {
        var fg = GetForegroundWindow();
        if (fg == 0) return false;
        return fg == _pill.Hwnd
            || fg == _panel.Hwnd
            || _windows.IsOwnWindow(fg)
            || DeskPanelWindow.FromHwnd(fg) is not null;
    }

    private void OnUi(Action action)
    {
        if (_disposed) return;
        if (_dispatcher.HasThreadAccess) action();
        else _dispatcher.TryEnqueue(() => { if (!_disposed) action(); });
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        App.Desk.SelectionWatcher.Stop();
        App.Desk.DoubleCopyWatcher.Stop();
        App.Desk.Shortcuts.ClearAll();
        _pill.Dispose();
        _panel.Dispose();
        _overlay.Dispose();
        _copied.Dispose();
        _tray.Dispose();
    }

    [DllImport("user32.dll")]
    private static extern nint GetForegroundWindow();

    [DllImport("user32.dll")]
    private static extern uint GetClipboardSequenceNumber();
}
