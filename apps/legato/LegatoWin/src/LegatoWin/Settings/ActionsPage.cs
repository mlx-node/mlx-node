#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Input;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;

namespace LegatoWin.Settings;

/// <summary>
/// Header primary DeskMenu for creating a blank action or starting from one of the 4 ActionTemplates.
/// Ported 1:1 from LegatoMac/Settings/ActionEditor.swift NewActionMenu.
/// </summary>
public sealed class NewActionMenu : UserControl
{
    public NewActionMenu(Action<WritingAction> onBegin)
    {
        var label = new TextBlock
        {
            Text = "New action",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var menu = new DeskMenu
        {
            Title = "New action",
            Look = MenuLook.Main,
            TriggerContent = label,
            GroupsProvider = () => BuildGroups(onBegin),
        };

        Content = menu;
    }

    private static IReadOnlyList<MenuGroup> BuildGroups(Action<WritingAction> onBegin)
    {
        var blank = new MenuRow(
            id: string.Empty,
            title: "Blank action",
            pick: () => onBegin(WritingAction.Create(string.Empty, string.Empty, symbol: "sparkles")))
        {
            Note = "Say in your own words what the model must do.",
            Icon = "plus",
        };

        var templates = ActionTemplates.All.Select(template =>
            new MenuRow(
                id: template.Id,
                title: template.Name,
                pick: () => onBegin(template with { Id = Guid.NewGuid().ToString() }))
            {
                Note = template.Instruction,
                Icon = template.Symbol,
            });

        return
        [
            new MenuGroup([blank]),
            new MenuGroup("To begin with", templates),
        ];
    }
}

/// <summary>
/// Actions settings page: toggles between the ordered action list and ActionEditor based on DeskModel.Draft.
/// Ported 1:1 from LegatoMac/Settings/ActionsPage.swift.
/// </summary>
public sealed class ActionsPage : UserControl
{
    private readonly DeskModel _app;
    private readonly ContentPresenter _host;
    private string? _showingDraftId;

    public ActionsPage(DeskModel app)
    {
        _app = app;
        _host = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };
        Content = _host;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;

        SyncView(animate: false);
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.Draft.Changed += OnDraftChanged;
        SyncView(animate: false);
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.Draft.Changed -= OnDraftChanged;
    }

    private void OnDraftChanged()
    {
        DispatcherQueue?.TryEnqueue(() => SyncView(animate: true));
    }

    private void SyncView(bool animate)
    {
        string? draftId = _app.Draft.Action?.Id;
        if (_host.Content is not null && draftId == _showingDraftId)
        {
            return;
        }

        _showingDraftId = draftId;
        UIElement view = draftId is null ? new ActionListView(_app) : new ActionEditor(_app);
        _host.Content = view;
        if (animate)
        {
            ArcMotion.AnimateEntrance(view, offsetY: 6, duration: ArcMotion.Fast);
        }
    }
}

/// <summary>
/// Ordered list of all actions with enable switches, move up/down buttons, Alt+Up/Down keyboard reordering,
/// "In the pill" badges, click-to-edit, and right-click context menu.
/// </summary>
internal sealed class ActionListView : UserControl
{
    private readonly DeskModel _app;
    private readonly RowGroup _listGroup;

    public ActionListView(DeskModel app)
    {
        _app = app;

        _listGroup = new RowGroup();

        var body = new SettingsPageBody(
            "The panel has the actions of the pill first, then Check, then the others in this order.");
        body.Add(_listGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => Rebuild();

        Rebuild();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        Rebuild();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(Rebuild);
    }

    private void Rebuild()
    {
        _listGroup.ClearRows();
        WritingSettings settings = _app.Settings;
        IReadOnlyList<WritingAction> actions = settings.Actions;
        HashSet<string> inPill = settings.PillPlaces().ToHashSet(StringComparer.Ordinal);

        for (int i = 0; i < actions.Count; i++)
        {
            WritingAction action = actions[i];
            int index = i;
            int count = actions.Count;
            _listGroup.AddRow(BuildActionRow(action, index, count, inPill.Contains(action.Id)));
        }
    }

    private void MoveAction(string id, int delta)
    {
        IReadOnlyList<WritingAction> actions = _app.Settings.Actions;
        int current = -1;
        for (int i = 0; i < actions.Count; i++)
        {
            if (actions[i].Id == id) { current = i; break; }
        }
        if (current < 0) return;

        int target = Math.Clamp(current + delta, 0, actions.Count - 1);
        if (target == current) return;
        _app.Store.Update(s => s.MoveAction(id, target));
    }

    private UIElement BuildActionRow(WritingAction action, int index, int count, bool isInPill)
    {
        ElementTheme theme = ActualTheme;
        string actionId = action.Id;
        bool isOn = action.IsOn;

        // Reorder up/down buttons (subtle, crisp, keyboard-friendly)
        var upBtn = ArcUi.CreateIconButton($"Move {action.ShownName} up", "arrow.up", 12, () => MoveAction(actionId, -1));
        upBtn.IsEnabled = index > 0;
        upBtn.Width = 24;
        upBtn.Height = 24;
        upBtn.MinWidth = 24;
        upBtn.MinHeight = 24;

        var downBtn = ArcUi.CreateIconButton($"Move {action.ShownName} down", "arrow.down", 12, () => MoveAction(actionId, 1));
        downBtn.IsEnabled = index + 1 < count;
        downBtn.Width = 24;
        downBtn.Height = 24;
        downBtn.MinWidth = 24;
        downBtn.MinHeight = 24;

        var movePanel = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(8, 0, 4, 0),
        };
        movePanel.Children.Add(upBtn);
        movePanel.Children.Add(downBtn);

        // Main clickable action button
        var icon = new LegatoIcon(action.Symbol, 17)
        {
            Foreground = action.Tone.ToArcTone().ColorBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var nameText = new TextBlock
        {
            Text = action.ShownName,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
            TextTrimming = TextTrimming.CharacterEllipsis,
        };

        var labelStack = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 10,
            VerticalAlignment = VerticalAlignment.Center,
        };
        labelStack.Children.Add(icon);
        labelStack.Children.Add(nameText);

        if (isInPill)
        {
            labelStack.Children.Add(new ArcBadge
            {
                Text = "In the pill",
                Tone = ArcTone.Neutral,
                VerticalAlignment = VerticalAlignment.Center,
            });
        }

        var chevron = new LegatoIcon("chevron.forward", 14)
        {
            Foreground = ArcTheme.TertiaryBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var openGrid = new Grid
        {
            MinHeight = 42,
            Padding = new Thickness(6, 0, 8, 0),
            ColumnSpacing = 8,
            Opacity = isOn ? 1.0 : 0.5,
        };
        openGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        openGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(labelStack, 0);
        Grid.SetColumn(chevron, 1);
        openGrid.Children.Add(labelStack);
        openGrid.Children.Add(chevron);

        var openChrome = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Child = openGrid,
        };

        var openButton = ArcUi.CreateButton(openChrome, ArcButtonKind.Quiet, () => _app.Draft.Open(action));
        openButton.HorizontalAlignment = HorizontalAlignment.Stretch;
        openButton.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        AutomationProperties.SetName(openButton, action.ShownName);
        AutomationProperties.SetHelpText(openButton, "Opens it to change it. Press Alt+Up or Alt+Down to reorder.");

        openButton.PointerEntered += (_, _) => openChrome.Background = ArcTheme.HoverBrush(ActualTheme);
        openButton.PointerExited += (_, _) => openChrome.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
        openButton.KeyDown += (_, e) =>
        {
            bool altDown = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Menu) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
            if (!altDown) return;
            if (e.Key == VirtualKey.Up && index > 0)
            {
                MoveAction(actionId, -1);
                e.Handled = true;
            }
            else if (e.Key == VirtualKey.Down && index + 1 < count)
            {
                MoveAction(actionId, 1);
                e.Handled = true;
            }
        };

        // Enable switch
        var toggle = new DeskSwitch
        {
            IsOn = isOn,
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(8, 0, 14, 0),
        };
        AutomationProperties.SetName(toggle, $"Show {action.ShownName}");
        toggle.Toggled += (_, nextOn) =>
        {
            _app.Store.Update(s =>
            {
                WritingAction? current = s.Actions.FirstOrDefault(a => a.Id == actionId);
                return current is not null ? s.SaveAction(current with { IsOn = nextOn }) : s;
            });
        };

        var rowGrid = new Grid
        {
            MinHeight = 42,
        };
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(movePanel, 0);
        Grid.SetColumn(openButton, 1);
        Grid.SetColumn(toggle, 2);
        rowGrid.Children.Add(movePanel);
        rowGrid.Children.Add(openButton);
        rowGrid.Children.Add(toggle);

        DeskContextMenu.Attach(rowGrid, action.ShownName, () =>
        [
            new MenuGroup([new MenuRow("change", "Change", () => _app.Draft.Open(action)) { Icon = "pencil" }]),
            new MenuGroup([
                new MenuRow("up", "Move up", () => MoveAction(actionId, -1)) { Icon = "arrow.up", IsOn = index > 0 },
                new MenuRow("down", "Move down", () => MoveAction(actionId, 1)) { Icon = "arrow.down", IsOn = index + 1 < count },
            ]),
        ]);

        return rowGrid;
    }
}
