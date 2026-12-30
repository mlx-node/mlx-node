#nullable enable

using System;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.Design;
using LegatoWin.Pill;
using LegatoWin.Windows;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Screen;

/// <summary>
/// Brief non-activating confirmation toast ("The text is copied") shown beside a screen OCR capture
/// when Copy-screen-text mode is enabled. Ported 1:1 from LegatoMac/Screen/CopiedNote.swift.
/// </summary>
public sealed class CopiedNoteWindow : IDisposable
{
    public const string Words = "The text is copied";
    private static readonly TimeSpan AutoDismissDuration = TimeSpan.FromSeconds(1.8);

    private readonly DispatcherQueue? _dispatcher;
    private DeskPanelWindow? _window;
    private CancellationTokenSource? _dismissCts;
    private bool _disposed;

    public CopiedNoteWindow(DispatcherQueue? dispatcher = null)
    {
        _dispatcher = dispatcher ?? DispatcherQueue.GetForCurrentThread();
    }

    /// <summary>Shows the confirmation note beside <paramref name="placeDip"/> and dismisses it after 1.8s.</summary>
    public void Show(RectF placeDip)
    {
        if (_disposed) return;

        if (_dispatcher is not null && !_dispatcher.HasThreadAccess)
        {
            _dispatcher.TryEnqueue(() => ShowCore(placeDip));
            return;
        }

        ShowCore(placeDip);
    }

    public void Close()
    {
        CancelTimer();
        DeskPanelWindow? window = _window;
        _window = null;
        if (window is null) return;

        _ = window.LeaveAsync(() =>
        {
            try { window.Close(); }
            catch { }
        });
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Close();
    }

    private void ShowCore(RectF placeDip)
    {
        Close();

        RectF workArea = DeskPanelWindow.GetWorkAreaDip(placeDip);
        var view = new CopiedNoteView();
        var window = new DeskPanelWindow(
            takesKeys: false,
            cornerRadius: PillView.Radius,
            useGround: true,
            fitsHeight: false,
            content: view)
        {
            Title = Words,
        };
        AutomationProperties.SetName(window.RootElement, Words);

        SizeF wanted = window.MeasureContent();
        SizeF size = new(Math.Max(140, wanted.Width), Math.Max(38, wanted.Height));
        var pointer = new PointF(placeDip.MidX, placeDip.MinY);
        RectF frame = PillPlace.Frame(size, placeDip, pointer, workArea);

        _window = window;
        window.ShowRise(frame);

        if (FrameworkElementAutomationPeer.FromElement(view) is { } peer)
        {
            peer.RaiseNotificationEvent(
                AutomationNotificationKind.ActionCompleted,
                AutomationNotificationProcessing.ImportantMostRecent,
                Words,
                "LegatoCopiedNote");
        }

        var cts = new CancellationTokenSource();
        _dismissCts = cts;
        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(AutoDismissDuration, cts.Token).ConfigureAwait(false);
                if (!cts.IsCancellationRequested && !_disposed)
                {
                    if (_dispatcher is not null)
                        _dispatcher.TryEnqueue(() => DismissIfCurrent(window));
                    else
                        DismissIfCurrent(window);
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    private void DismissIfCurrent(DeskPanelWindow window)
    {
        if (!ReferenceEquals(_window, window)) return;
        _window = null;
        _ = window.LeaveAsync(() =>
        {
            try { window.Close(); }
            catch { }
        });
    }

    private void CancelTimer()
    {
        if (_dismissCts is not null)
        {
            _dismissCts.Cancel();
            _dismissCts.Dispose();
            _dismissCts = null;
        }
    }
}

/// <summary>
/// Content of <see cref="CopiedNoteWindow"/>: green animated checkmark + "The text is copied", height 38, horizontal padding 14.
/// </summary>
public sealed class CopiedNoteView : UserControl
{
    private readonly LegatoIcon _checkIcon;
    private readonly TextBlock _label;

    public CopiedNoteView()
    {
        _checkIcon = new LegatoIcon("checkmark", 16)
        {
            AutoDraw = true,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _label = new TextBlock
        {
            Text = CopiedNoteWindow.Words,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            Padding = new Thickness(14, 0, 14, 0),
            Height = 38,
            VerticalAlignment = VerticalAlignment.Center,
        };
        row.Children.Add(_checkIcon);
        row.Children.Add(_label);

        Content = row;
        IsTabStop = false;
        AutomationProperties.SetName(this, CopiedNoteWindow.Words);
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _checkIcon.Foreground = ArcTheme.SuccessBrush(theme);
        _label.Foreground = ArcTheme.ForegroundBrush(theme);
    }
}
