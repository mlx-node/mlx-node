namespace LegatoWin.AppState;

public enum SettingsPage
{
    Model,
    Compare,
    Pill,
    Shortcuts,
    Actions,
    Languages,
    Words,
    Voice,
    Apps,
    Permissions,
    General
}

public static class SettingsPageMeta
{
    public static readonly SettingsPage[][] Groups =
    [
        [SettingsPage.Model, SettingsPage.Compare],
        [SettingsPage.Pill, SettingsPage.Shortcuts, SettingsPage.Actions, SettingsPage.Languages, SettingsPage.Words, SettingsPage.Voice],
        [SettingsPage.Apps, SettingsPage.Permissions, SettingsPage.General]
    ];

    public static readonly SettingsPage[] All = Groups.SelectMany(g => g).ToArray();

    public static string Title(this SettingsPage page) => page switch
    {
        SettingsPage.Model => "Model",
        SettingsPage.Compare => "Compare",
        SettingsPage.Pill => "Pill",
        SettingsPage.Shortcuts => "Shortcuts",
        SettingsPage.Actions => "Actions",
        SettingsPage.Languages => "Languages",
        SettingsPage.Words => "Words and rules",
        SettingsPage.Voice => "Voice",
        SettingsPage.Apps => "Apps",
        SettingsPage.Permissions => "System access",
        SettingsPage.General => "General",
        _ => "Model"
    };

    public static string Symbol(this SettingsPage page) => page switch
    {
        SettingsPage.Model => "cpu",
        SettingsPage.Compare => "rectangle.split.3x1",
        SettingsPage.Pill => "capsule",
        SettingsPage.Shortcuts => "command",
        SettingsPage.Actions => "wand.and.stars",
        SettingsPage.Languages => "globe",
        SettingsPage.Words => "character.book.closed",
        SettingsPage.Voice => "speaker.wave.2",
        SettingsPage.Apps => "square.grid.2x2",
        SettingsPage.Permissions => "hand.raised",
        SettingsPage.General => "gearshape",
        _ => "cpu"
    };
}
