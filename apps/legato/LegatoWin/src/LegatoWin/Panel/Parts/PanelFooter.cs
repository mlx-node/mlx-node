#nullable enable

using System;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Panel;

/// <summary>
/// Panel footer bar:
/// - 1px top hairline
/// - Optional Replace outcome or clipboard-warning banner
/// - Left: Compare toggle button (opens Settings.Compare when none picked; hidden for Check)
/// - Right: Copy button (morphs to checkmark in place without shifting width) + Replace button
///   (with quiet Ctrl+R hint when the panel has focus and the pointer is not hovering the action buttons).
/// Ported 1:1 from LegatoMac/Panel/Parts/PanelFooter.swift.
/// </summary>
public sealed class PanelFooter : UserControl
{
    private const string ClipboardAdvice = "Copy something else, and open the text again.";

    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelBounds _bounds;

    private readonly Border _bannerHost;
    private readonly HintLine _bannerLine;

    private readonly Button _compareButton;
    private readonly Border _compareBorder;
    private readonly LegatoIcon _compareIcon;
    private readonly TextBlock _compareLabel;

    private readonly StackPanel _rightActions;
    private readonly Button _copyButton;
    private readonly TextBlock _copyText;
    private readonly LegatoIcon _copyCheck;

    private readonly Button _replaceButton;
    private readonly QuietKeys _replaceKeys;

    private bool _isPointerOverActions;
    private bool _showsKeys;
    private bool _lastCopyWasPrimary;
    private bool _lastCopied;

    public bool IsPointerOverActions => _isPointerOverActions;
    public event Action<bool>? PointerOverActionsChanged;

    public PanelFooter(DeskModel app, PanelModel model, PanelBounds bounds)
    {
        _app = app;
        _model = model;
        _bounds = bounds;
        _showsKeys = bounds.HasKeys;

        var topLine = new Hairline();

        _bannerLine = new HintLine(string.Empty, Tone.Warning);
        _bannerHost = new Border
        {
            Padding = new Thickness(PanelUi.Edge, 10, PanelUi.Edge, 2),
            Child = _bannerLine,
            Visibility = Visibility.Collapsed,
        };

        // Compare toggle button
        _compareIcon = new LegatoIcon("rectangle.split.2x1", 15) { VerticalAlignment = VerticalAlignment.Center };
        _compareLabel = new TextBlock
        {
            Text = "Compare",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var compareRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 7,
            VerticalAlignment = VerticalAlignment.Center,
        };
        compareRow.Children.Add(_compareIcon);
        compareRow.Children.Add(_compareLabel);

        _compareBorder = new Border
        {
            Padding = new Thickness(10, 0, 10, 0),
            MinHeight = 32,
            CornerRadius = new CornerRadius(12),
            Child = compareRow,
        };

        _compareButton = new Button
        {
            Content = _compareBorder,
            Padding = new Thickness(0),
            MinHeight = 32,
            CornerRadius = new CornerRadius(12),
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_compareButton, "ArcPlainButtonStyle");
        _compareButton.Padding = new Thickness(0);
        _compareButton.MinHeight = 32;
        _compareButton.CornerRadius = new CornerRadius(12);
        ArcFocusRing.SetRadius(_compareButton, 12);
        _compareButton.Click += (_, _) =>
        {
            if (_model.Compared.Count == 0)
                _app.ShowSettings(SettingsPage.Compare);
            else
                _model.ToggleCompare();
        };

        // Copy button (in-place checkmark morph)
        _copyText = new TextBlock
        {
            Text = "Copy",
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _copyCheck = new LegatoIcon("checkmark", 15)
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            Visibility = Visibility.Collapsed,
        };
        var copyContent = new Grid();
        copyContent.Children.Add(_copyText);
        copyContent.Children.Add(_copyCheck);

        _copyButton = new Button
        {
            Content = copyContent,
            CornerRadius = new CornerRadius(12),
            UseSystemFocusVisuals = false,
        };
        ArcFocusRing.SetRadius(_copyButton, 12);
        _copyButton.Click += (_, _) => _model.Copy();

        // Replace button
        _replaceKeys = new QuietKeys("Ctrl+R")
        {
            Opacity = 0.6,
            Visibility = Visibility.Collapsed,
        };
        var replaceContent = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            VerticalAlignment = VerticalAlignment.Center,
        };
        replaceContent.Children.Add(new TextBlock
        {
            Text = "Replace",
            VerticalAlignment = VerticalAlignment.Center,
        });
        replaceContent.Children.Add(_replaceKeys);

        _replaceButton = new Button
        {
            Content = replaceContent,
            CornerRadius = new CornerRadius(12),
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_replaceButton, "ArcPrimaryButtonStyle");
        _replaceButton.CornerRadius = new CornerRadius(12);
        ArcFocusRing.SetRadius(_replaceButton, 12);
        _replaceButton.Click += (_, _) => _model.Replace();

        _rightActions = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _rightActions.Children.Add(_copyButton);
        _rightActions.Children.Add(_replaceButton);
        _rightActions.PointerEntered += (_, _) =>
        {
            _isPointerOverActions = true;
            PointerOverActionsChanged?.Invoke(true);
        };
        _rightActions.PointerExited += (_, _) =>
        {
            _isPointerOverActions = false;
            if (_showsKeys != _bounds.HasKeys)
            {
                _showsKeys = _bounds.HasKeys;
                Refresh();
            }
            PointerOverActionsChanged?.Invoke(false);
        };

        var bottomRow = new Grid { Padding = new Thickness(8) };
        bottomRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        bottomRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        bottomRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_compareButton, 0);
        Grid.SetColumn(_rightActions, 2);
        bottomRow.Children.Add(_compareButton);
        bottomRow.Children.Add(_rightActions);

        var outer = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };
        outer.Children.Add(topLine);
        outer.Children.Add(_bannerHost);
        outer.Children.Add(bottomRow);

        Content = outer;
        IsTabStop = false;

        Loaded += (_, _) => _bounds.Changed += OnBoundsChanged;
        Unloaded += (_, _) => _bounds.Changed -= OnBoundsChanged;
        ActualThemeChanged += (_, _) => Refresh();

        ApplyCopyButtonStyle(isPrimary: !_model.HasPlace, force: true);
        Refresh();
    }

    private void OnBoundsChanged()
    {
        if (!_isPointerOverActions)
        {
            _showsKeys = _bounds.HasKeys;
        }
        Refresh();
    }

    public void Refresh()
    {
        ElementTheme theme = ActualTheme;

        // Outcome / clipboard warning banner
        if (_model.Outcome is { } outcome)
        {
            string? appName = _model.Work?.Origin.Source.Name;
            if (string.IsNullOrWhiteSpace(appName)) appName = null;
            var (text, tone) = outcome.Words(appName);
            _bannerLine.Update(text, tone);
            _bannerHost.Visibility = Visibility.Visible;
        }
        else if (_model.LacksClipboard)
        {
            _bannerLine.Update(
                $"There is no Replace for this text now. {SourceWords.ClipboardWords} {ClipboardAdvice}",
                Tone.Warning);
            _bannerHost.Visibility = Visibility.Visible;
        }
        else
        {
            _bannerHost.Visibility = Visibility.Collapsed;
        }

        // Compare button (hidden for Check)
        bool isCheck = _model.Work?.CurrentQuestion.Choice.IsCheck == true;
        _compareButton.Visibility = isCheck ? Visibility.Collapsed : Visibility.Visible;
        if (!isCheck)
        {
            bool hasCompared = _model.Compared.Count > 0;
            bool isOn = _model.Compares && hasCompared;
            bool waits = _model.IsChanged && hasCompared;

            _compareButton.IsEnabled = !waits;
            _compareButton.Opacity = waits ? 0.4 : 1.0;
            _compareBorder.Background = isOn
                ? ArcTheme.PickedBrush(theme)
                : new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
            SolidColorBrush fg = isOn ? ArcTheme.ForegroundBrush(theme) : ArcTheme.SecondaryBrush(theme);
            _compareIcon.Foreground = fg;
            _compareLabel.Foreground = fg;

            ToolTipService.SetToolTip(
                _compareButton,
                isOn ? "Ask only the first model" : "Ask other models about this text too");
        }

        // Copy button
        bool hasPlace = _model.HasPlace;
        bool copyIsPrimary = !hasPlace;
        ApplyCopyButtonStyle(copyIsPrimary, force: false);

        bool isCopied = _model.CopiedId == PanelAnswer.MainId;
        _copyButton.IsEnabled = _model.Copyable is not null;
        _copyText.Opacity = isCopied ? 0.0 : 1.0;
        _copyCheck.Visibility = isCopied ? Visibility.Visible : Visibility.Collapsed;
        _copyCheck.Foreground = copyIsPrimary
            ? ArcTheme.BackgroundBrush(theme)
            : ArcTheme.SuccessBrush(theme);

        if (isCopied && !_lastCopied && IsLoaded)
        {
            _copyCheck.DrawIn();
        }
        _lastCopied = isCopied;

        AutomationProperties.SetName(_copyButton, isCopied ? "Copied" : "Copy");
        ToolTipService.SetToolTip(_copyButton, PanelUi.FormatTooltip("Copy the answer", "Ctrl+C", _bounds.HasKeys));

        // Replace button
        _replaceButton.Visibility = hasPlace ? Visibility.Visible : Visibility.Collapsed;
        if (hasPlace)
        {
            _replaceButton.IsEnabled = _model.Replacement is not null;
            _replaceKeys.Visibility = _showsKeys ? Visibility.Visible : Visibility.Collapsed;
            _replaceKeys.Foreground = ArcTheme.BackgroundBrush(theme);
            ToolTipService.SetToolTip(
                _replaceButton,
                PanelUi.FormatTooltip("Put the answer in the place of your text", "Ctrl+R", _bounds.HasKeys));
        }
    }

    private void ApplyCopyButtonStyle(bool isPrimary, bool force)
    {
        if (!force && _lastCopyWasPrimary == isPrimary) return;
        _lastCopyWasPrimary = isPrimary;
        PanelUi.ApplyStyle(_copyButton, isPrimary ? "ArcPrimaryButtonStyle" : "ArcSecondaryButtonStyle");
        _copyButton.CornerRadius = new CornerRadius(12);
        ArcFocusRing.SetRadius(_copyButton, 12);
    }
}
