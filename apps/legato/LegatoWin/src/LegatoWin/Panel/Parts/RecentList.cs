#nullable enable

using System;
using System.Collections.Generic;
using LegatoCore.Shared;
using LegatoWin.Design;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Panel;

/// <summary>
/// Up to 20 in-memory recent texts inside a <see cref="GlideArea"/> with 1px hairline separators.
/// Ported 1:1 from LegatoMac/Panel/Parts/RecentList.swift.
/// </summary>
public sealed class RecentList : UserControl
{
    private readonly PanelModel _model;
    private readonly GlideArea _glideArea;
    private readonly StackPanel _rowsStack;

    public RecentList(PanelModel model)
    {
        _model = model;

        _rowsStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 0,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };

        _glideArea = new GlideArea
        {
            Radius = 12,
            Margin = new Thickness(8),
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        _glideArea.Children.Add(_rowsStack);

        Content = _glideArea;
        IsTabStop = false;

        Loaded += (_, _) => Refresh();
        ActualThemeChanged += (_, _) => Refresh();
        Refresh();
    }

    public void Refresh()
    {
        ElementTheme theme = ActualTheme;
        _rowsStack.Children.Clear();

        IReadOnlyList<PanelWork> items = _model.Recent;
        for (int i = 0; i < items.Count; i++)
        {
            if (i > 0)
            {
                _rowsStack.Children.Add(new Hairline
                {
                    Margin = new Thickness(10, 1, 10, 1),
                });
            }

            PanelWork work = items[i];
            _rowsStack.Children.Add(BuildRow(work, theme));
        }

        _glideArea.RefreshItems();
    }

    private Button BuildRow(PanelWork work, ElementTheme theme)
    {
        ActionChoice choice = work.CurrentQuestion.Choice;
        string sourcePreview = PanelUi.WordsLine(work.Text.Length > 300 ? work.Text[..300] : work.Text);
        string answerPreview = FormatAnswerPreview(work);

        var icon = new LegatoIcon(choice.Symbol, 16)
        {
            Foreground = choice.Tone.ToArcTone().ColorBrush(theme),
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 2, 0, 0),
        };

        var sourceText = new TextBlock
        {
            Text = sourcePreview,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            MaxLines = 2,
            TextWrapping = TextWrapping.Wrap,
            TextTrimming = TextTrimming.CharacterEllipsis,
        };

        var answerText = new TextBlock
        {
            Text = answerPreview,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.SecondaryBrush(theme),
            MaxLines = 2,
            TextWrapping = TextWrapping.Wrap,
            TextTrimming = TextTrimming.CharacterEllipsis,
        };

        var textStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 2,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        textStack.Children.Add(sourceText);
        textStack.Children.Add(answerText);

        var rowGrid = new Grid
        {
            ColumnSpacing = 10,
            Padding = new Thickness(10, 9, 10, 9),
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(icon, 0);
        Grid.SetColumn(textStack, 1);
        rowGrid.Children.Add(icon);
        rowGrid.Children.Add(textStack);

        var button = new Button
        {
            Content = rowGrid,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            Padding = new Thickness(0),
            CornerRadius = new CornerRadius(12),
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(button, "ArcQuietButtonStyle");
        button.Padding = new Thickness(0);
        button.HorizontalAlignment = HorizontalAlignment.Stretch;
        button.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        button.CornerRadius = new CornerRadius(12);
        ArcFocusRing.SetRadius(button, 12);
        GlideArea.SetTrack(button, true);
        GlideArea.SetSqueeze(button, 1.0);
        AutomationProperties.SetName(button, $"{choice.Name}, {sourcePreview}, {answerPreview}");

        button.Click += (_, _) => _model.Show(work);
        return button;
    }

    private static string FormatAnswerPreview(PanelWork work)
    {
        if (work.IsUnsent) return "Not sent yet";
        string ans = work.ShownAnswer;
        if (string.IsNullOrWhiteSpace(ans)) return "No answer yet";
        return PanelUi.WordsLine(ans.Length > 300 ? ans[..300] : ans);
    }
}

/// <summary>
/// Footer for the Recent page: in-memory privacy notice + "Forget them" button.
/// </summary>
public sealed class RecentFoot : UserControl
{
    private readonly TextBlock _note;

    public RecentFoot(PanelModel model)
    {
        _note = new TextBlock
        {
            Text = "They are only in memory, until Legato quits.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(10, 0, 0, 0),
        };

        Button forgetBtn = PanelUi.CreateSecondaryButton("Forget them", model.ForgetRecent);

        var row = new Grid
        {
            Padding = new Thickness(8),
            ColumnSpacing = 8,
        };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_note, 0);
        Grid.SetColumn(forgetBtn, 1);
        row.Children.Add(_note);
        row.Children.Add(forgetBtn);

        var outer = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };
        outer.Children.Add(new Hairline());
        outer.Children.Add(row);

        Content = outer;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        _note.Foreground = ArcTheme.SecondaryBrush(ActualTheme);
    }
}
