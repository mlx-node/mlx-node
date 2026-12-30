#nullable enable

using System;
using System.IO;
using System.Threading.Tasks;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Settings;

/// <summary>
/// 560px modal displaying open-source font and icon licenses bundled in Assets\Licenses\.
/// Ported 1:1 from LegatoMac/Settings/GeneralPage.swift LicensesSheet.
/// </summary>
public static class LicensesDialog
{
    private static readonly (string Id, string Label, string FileName)[] Works =
    [
        ("inter", "Inter", "Inter-OFL.txt"),
        ("geist", "Geist and Geist Mono", "Geist-OFL.txt"),
        ("lucide", "Lucide", "Lucide-ISC.txt"),
    ];

    public static async Task ShowAsync(XamlRoot? xamlRoot)
    {
        if (xamlRoot is null) return;

        var dialog = new ContentDialog
        {
            XamlRoot = xamlRoot,
            MaxWidth = 600,
        };
        dialog.Resources["ContentDialogMaxWidth"] = 600.0;

        var title = new TextBlock
        {
            Text = "Licenses",
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title3),
        };
        AutomationProperties.SetHeadingLevel(title, AutomationHeadingLevel.Level2);

        var intro = new TextBlock
        {
            Text = "Legato uses these fonts and icons of Lucide.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
        };

        var licenseText = new TextBlock
        {
            Text = ReadLicense(Works[0].FileName),
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            LineHeight = 18,
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true,
            Padding = new Thickness(14),
        };

        var scroll = new ScrollViewer
        {
            Height = 300,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = licenseText,
        };

        var card = ArcUi.CreateCard(scroll, ArcTheme.CardRadius);

        var segments = new ArcSegments();
        segments.SetItems(
            ("inter", "Inter"),
            ("geist", "Geist and Geist Mono"),
            ("lucide", "Lucide"));
        segments.SelectionChanged += (_, item) =>
        {
            foreach (var work in Works)
            {
                if (work.Id == item.Id)
                {
                    licenseText.Text = ReadLicense(work.FileName);
                    scroll.ChangeView(null, 0, null, disableAnimation: true);
                    break;
                }
            }
        };

        var doneButton = ArcUi.CreateButton("Done", ArcButtonKind.Primary, () => dialog.Hide());
        doneButton.HorizontalAlignment = HorizontalAlignment.Right;

        var stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 16,
            MinWidth = 460,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        stack.Children.Add(title);
        stack.Children.Add(intro);
        stack.Children.Add(segments);
        stack.Children.Add(card);
        stack.Children.Add(doneButton);

        void SyncTheme()
        {
            ElementTheme theme = stack.ActualTheme;
            title.Foreground = ArcTheme.ForegroundBrush(theme);
            intro.Foreground = ArcTheme.SecondaryBrush(theme);
            licenseText.Foreground = ArcTheme.ForegroundBrush(theme);
        }

        stack.ActualThemeChanged += (_, _) => SyncTheme();
        stack.KeyDown += (_, e) =>
        {
            if (e.Key == global::Windows.System.VirtualKey.Escape)
            {
                e.Handled = true;
                dialog.Hide();
            }
        };
        SyncTheme();

        dialog.Content = stack;

        try
        {
            await dialog.ShowAsync();
        }
        catch
        {
            // Ignore dialog contention
        }
    }

    private static string ReadLicense(string fileName)
    {
        try
        {
            string path = Path.Combine(AppContext.BaseDirectory, "Assets", "Licenses", fileName);
            if (File.Exists(path))
            {
                return File.ReadAllText(path);
            }
        }
        catch
        {
            // Fall through to missing message
        }
        return $"License file {fileName} could not be read.";
    }
}
