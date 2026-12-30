#nullable enable

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Menu;
using LegatoWin.Windows;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml.Automation;

namespace LegatoWin.Pill;

/// <summary>
/// An action picked from the floating pill, along with the pill's screen geometry so the panel can grow out of it.
/// </summary>
public sealed record PillPick(
    ActionChoice Choice,
    IReadOnlyList<ActionChoice> Choices,
    RectF Frame,
    RectF? LabelFrame = null,
    IntPtr MonitorHandle = 0);

/// <summary>
/// Manages the non-activating floating pill beside newly selected text.
/// Ported 1:1 from LegatoMac/Pill/PillController.swift.
/// </summary>
public sealed class PillController : IDisposable
{
    private readonly DeskModel _app;
    private readonly DispatcherQueue? _dispatcher;

    private DeskPanelWindow? _window;
    private CancellationTokenSource? _delayCts;
    private bool _disposed;

    /// <summary>Callback invoked when the user selects an action from the pill or its overflow menu.</summary>
    public Action<DeskText, PillPick>? OnPick { get; set; }

    /// <summary>Event raised when the user selects an action from the pill or its overflow menu.</summary>
    public event Action<DeskText, PillPick>? Picked;

    /// <summary>True while the pill window is currently visible.</summary>
    public bool IsShown => _window?.IsShown == true;

    /// <summary>Native HWND of the active pill window, or <see cref="IntPtr.Zero"/>.</summary>
    public IntPtr Hwnd => _window?.Hwnd ?? IntPtr.Zero;

    public PillController(DeskModel app, DispatcherQueue? dispatcher = null)
    {
        _app = app;
        _dispatcher = dispatcher ?? DispatcherQueue.GetForCurrentThread();
    }

    /// <summary>Shows the pill for <paramref name="text"/> after the configured <see cref="DeskSettings.PillDelay"/>.</summary>
    public void Offer(DeskText text)
    {
        if (_disposed) return;

        Close();
        List<ActionChoice> choices = ActionChoice.Pill(_app.Settings, text.Text);
        if (choices.Count == 0) return;

        double delaySeconds = _app.Settings.Desk.PillDelay;
        if (delaySeconds <= 0)
        {
            RunOnUi(() => Show(text, choices));
            return;
        }

        var cts = new CancellationTokenSource();
        _delayCts = cts;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(delaySeconds), cts.Token).ConfigureAwait(false);
                if (!cts.IsCancellationRequested && !_disposed)
                {
                    RunOnUi(() =>
                    {
                        if (!cts.IsCancellationRequested && !_disposed)
                        {
                            Show(text, choices);
                        }
                    });
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    /// <summary>Dismisses the pill with a fast fade-out animation and cancels any pending delay.</summary>
    public void Close()
    {
        CancelDelay();
        DeskPanelWindow? window = _window;
        _window = null;
        if (window is null) return;

        MenuCenter.Shared.CloseForWindow(window.Hwnd);
        _ = window.LeaveAsync(() =>
        {
            try { window.Close(); }
            catch { }
        });
    }

    /// <summary>
    /// Hands the pill's screen position over to the panel immediately without fading so the panel morphs seamlessly in place.
    /// </summary>
    public void HandOver()
    {
        CancelDelay();
        DeskPanelWindow? window = _window;
        _window = null;
        if (window is null) return;

        MenuCenter.Shared.CloseForWindow(window.Hwnd);
        window.HideImmediate();
        try { window.Close(); }
        catch { }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Close();
    }

    private void Show(DeskText text, IReadOnlyList<ActionChoice> choices)
    {
        if (_disposed) return;

        PointF pointer = DeskPanelWindow.GetCursorPositionDip();
        RectF anchor = text.SelectionRect ?? new RectF(pointer.X, pointer.Y, 0, 0);
        // Prefer the monitor resolved directly from the physical selection rect (accurate for multi-monitor spanning windows).
        IntPtr sourceMonitor = text.MonitorHandle != 0
            ? text.MonitorHandle
            : (text.SelectionRect is null ? DeskPanelWindow.GetMonitorForWindow(text.Source.WindowHandle) : IntPtr.Zero);
        RectF rawWorkArea = DeskPanelWindow.GetWorkAreaDip(anchor, sourceMonitor);
        var insetArea = new RectF(
            rawWorkArea.MinX + 4.0,
            rawWorkArea.MinY + 4.0,
            Math.Max(0, rawWorkArea.Width - 8.0),
            Math.Max(0, rawWorkArea.Height - 8.0));

        var places = new PillPlaces();
        DeskPanelWindow? window = null;

        var view = new PillView(
            app: _app,
            choices: choices,
            source: text.Source,
            pick: choice =>
            {
                if (window is null || !ReferenceEquals(_window, window)) return;
                // Keep the pill in place until the text is ready and prevent a second click.
                window.IgnoresMouseEvents = true;
                places.Frames.TryGetValue(choice.Id, out RectF labelFrame);
                RectF? resolvedLabel = places.Frames.ContainsKey(choice.Id) && !labelFrame.IsEmpty
                    ? labelFrame
                    : null;
                var pick = new PillPick(choice, choices, window.DipFrame, resolvedLabel, window.AnchorMonitor);
                OnPick?.Invoke(text, pick);
                Picked?.Invoke(text, pick);
            },
            close: Close,
            places: places);

        window = new DeskPanelWindow(
            takesKeys: false,
            cornerRadius: PillView.Radius,
            useGround: true,
            fitsHeight: false,
            content: view)
        {
            Title = "Legato",
            AnchorMonitor = sourceMonitor,
        };
        AutomationProperties.SetName(window.RootElement, "Legato");

        SizeF wanted = window.MeasureContent();
        // Include 2px for the raised ground border if not already measured.
        SizeF frameSize = new(Math.Max(40, wanted.Width), Math.Max(38, wanted.Height));
        RectF frame = PillPlace.Frame(frameSize, text.SelectionRect, pointer, insetArea);

        _window = window;
        window.ShowRise(frame);
    }

    private void CancelDelay()
    {
        if (_delayCts is not null)
        {
            _delayCts.Cancel();
            _delayCts.Dispose();
            _delayCts = null;
        }
    }

    private void RunOnUi(Action action)
    {
        if (_dispatcher is not null && !_dispatcher.HasThreadAccess)
            _dispatcher.TryEnqueue(() => action());
        else
            action();
    }
}
