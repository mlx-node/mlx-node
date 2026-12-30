#nullable enable

using System;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Documents;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Settings;

/// <summary>
/// Reusable consent facts disclosure listing the exact 5 facts from CompanyFacts plus privacy policy link.
/// Ported 1:1 from LegatoMac/Settings/ConsentSheet.swift ConsentFacts.
/// </summary>
public sealed class ConsentFactsView : UserControl
{
    private readonly Provider _provider;
    private readonly bool _isSmall;
    private readonly StackPanel _root;

    public ConsentFactsView(Provider provider, bool isSmall = false)
    {
        _provider = provider;
        _isSmall = isSmall;

        _root = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = isSmall ? 10 : 14,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };

        Content = _root;
        ActualThemeChanged += (_, _) => Rebuild();
        Rebuild();
    }

    private void Rebuild()
    {
        _root.Children.Clear();
        ElementTheme theme = ActualTheme;

        var factsStack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = _isSmall ? 8 : 14,
        };

        factsStack.Children.Add(BuildFact(
            "text.alignleft",
            "What is sent",
            CompanyFacts.SentWords + " Never a picture.",
            ArcTone.Neutral,
            theme));

        string when = "When you start or compare an action. While the panel is pinned, also with each new selection." +
                      (_provider == Provider.Gemini ? " The natural voice sends the text that it reads." : string.Empty);
        factsStack.Children.Add(BuildFact("clock", "When", when, ArcTone.Neutral, theme));

        factsStack.Children.Add(BuildFact(
            "arrow.up.forward",
            "To whom",
            $"To {_provider.Company()}, straight from this PC with your own key. Legato has no server in between.",
            ArcTone.Neutral,
            theme));

        factsStack.Children.Add(BuildFact("calendar", "How long", _provider.KeptWords(), ArcTone.Neutral, theme));

        if (_provider.FreeKeyWords() is { } freeWords)
        {
            factsStack.Children.Add(BuildFact(
                "exclamationmark.triangle",
                "With a free key",
                freeWords,
                ArcTone.Warning,
                theme));
        }

        _root.Children.Add(factsStack);

        if (_provider.PolicyPage() is { } policyUri)
        {
            var linkText = new TextBlock
            {
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(_isSmall ? ArcTextStyle.Footnote : ArcTextStyle.Callout),
                Foreground = ArcTheme.ForegroundBrush(theme),
                VerticalAlignment = VerticalAlignment.Center,
            };
            var underline = new Underline();
            underline.Inlines.Add(new Run { Text = $"What {_provider.Company()} does with your data" });
            linkText.Inlines.Add(underline);

            var arrow = new LegatoIcon("arrow.up.right", 13)
            {
                Foreground = ArcTheme.ForegroundBrush(theme),
                VerticalAlignment = VerticalAlignment.Center,
            };

            var linkRow = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 6,
                VerticalAlignment = VerticalAlignment.Center,
            };
            linkRow.Children.Add(linkText);
            linkRow.Children.Add(arrow);

            var linkButton = ArcUi.CreateButton(linkRow, ArcButtonKind.Plain, () => ArcUi.OpenUri(policyUri));
            linkButton.HorizontalAlignment = HorizontalAlignment.Left;
            linkButton.Padding = new Thickness(4, 2, 6, 2);
            linkButton.MinHeight = 24;
            AutomationProperties.SetName(linkButton, $"What {_provider.Company()} does with your data");
            _root.Children.Add(linkButton);
        }
    }

    private Grid BuildFact(string symbol, string title, string text, ArcTone tone, ElementTheme theme)
    {
        UIElement leading = _isSmall
            ? new LegatoIcon(symbol, 15)
            {
                Foreground = tone.ColorBrush(theme),
                VerticalAlignment = VerticalAlignment.Top,
                Margin = new Thickness(0, 2, 0, 0),
            }
            : new IconTile(symbol, tone, isLarge: false)
            {
                VerticalAlignment = VerticalAlignment.Top,
            };

        var titleBlock = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };

        var bodyBlock = new TextBlock
        {
            Text = text,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };

        var words = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = _isSmall ? 1 : 2,
        };
        words.Children.Add(titleBlock);
        words.Children.Add(bodyBlock);

        var grid = new Grid { ColumnSpacing = _isSmall ? 10 : 12 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        if (leading is FrameworkElement leadingFe) Grid.SetColumn(leadingFe, 0);
        Grid.SetColumn(words, 1);
        grid.Children.Add(leading);
        grid.Children.Add(words);
        return grid;
    }
}

/// <summary>
/// 480px modal asking the user to allow or revoke sending text to a cloud provider.
/// Ported 1:1 from LegatoMac/Settings/ConsentSheet.swift ConsentSheet.
/// </summary>
public static class ConsentDialog
{
    public static async Task<bool> ShowAsync(
        XamlRoot? xamlRoot,
        DeskModel app,
        Provider provider,
        Action? onAllowed = null)
    {
        if (xamlRoot is null) return false;

        bool wasAllowed = app.IsAllowed(provider);
        bool accepted = false;

        var dialog = new ContentDialog
        {
            XamlRoot = xamlRoot,
            MaxWidth = 520,
        };

        var titleText = new TextBlock
        {
            Text = $"May {provider.Company()} get your text?",
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title2),
            CharacterSpacing = -20,
            TextWrapping = TextWrapping.Wrap,
        };
        AutomationProperties.SetHeadingLevel(titleText, AutomationHeadingLevel.Level2);

        var subtitleText = new TextBlock
        {
            Text = $"{provider.DisplayName()} needs a text to work on it.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        var header = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 6,
        };
        header.Children.Add(titleText);
        header.Children.Add(subtitleText);

        var facts = new ConsentFactsView(provider);

        var revokeButton = ArcUi.CreateButton(
            wasAllowed ? "Do not allow any more" : "Not now",
            ArcButtonKind.Secondary,
            () =>
            {
                app.Allow(provider, false);
                dialog.Hide();
            });

        var allowButton = ArcUi.CreateButton(
            wasAllowed ? "Keep it allowed" : "Allow",
            ArcButtonKind.Primary,
            () =>
            {
                if (!wasAllowed) app.Allow(provider, true);
                accepted = true;
                dialog.Hide();
                onAllowed?.Invoke();
            });

        var actions = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            HorizontalAlignment = HorizontalAlignment.Right,
        };
        actions.Children.Add(revokeButton);
        actions.Children.Add(allowButton);

        var content = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 20,
            Width = 432,
        };
        content.Children.Add(header);
        content.Children.Add(facts);
        content.Children.Add(actions);

        void SyncTheme()
        {
            ElementTheme theme = content.ActualTheme;
            titleText.Foreground = ArcTheme.ForegroundBrush(theme);
            subtitleText.Foreground = ArcTheme.SecondaryBrush(theme);
        }

        content.ActualThemeChanged += (_, _) => SyncTheme();
        content.KeyDown += (_, e) =>
        {
            if (e.Key == global::Windows.System.VirtualKey.Escape)
            {
                e.Handled = true;
                dialog.Hide();
            }
        };
        SyncTheme();

        dialog.Content = content;

        try
        {
            await dialog.ShowAsync();
        }
        catch
        {
            // Ignore dialog contention
        }

        return accepted;
    }
}
