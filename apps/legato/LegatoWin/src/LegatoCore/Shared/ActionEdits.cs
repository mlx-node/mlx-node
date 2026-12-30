using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>What a person does with the list of actions, and with the places in the pill.</summary>
public static class ActionEdits
{
    public const int MostInPill = 3;

    /// <summary>What is in the pill and still exists, in its places. Check is not an action of the list.</summary>
    public static List<string> PillPlaces(this WritingSettings settings) =>
        settings.Desk.PillActions
            .Where(id => id == ActionChoice.CheckId || settings.Actions.Any(a => a.Id == id))
            .Take(MostInPill)
            .ToList();

    public static WritingSettings SetPill(this WritingSettings settings, string? id, int place)
    {
        var ids = settings.PillPlaces();
        var isTaken = place >= 0 && place < ids.Count;
        if (id is not null && ids.IndexOf(id) is var old and >= 0)
        {
            if (isTaken) (ids[old], ids[place]) = (ids[place], ids[old]);
        }
        else if (id is not null)
        {
            if (isTaken) ids[place] = id;
            else if (ids.Count < MostInPill) ids.Add(id);
        }
        else if (isTaken)
        {
            ids.RemoveAt(place);
        }
        return settings with { Desk = settings.Desk with { PillActions = ids } };
    }

    public static WritingSettings MoveAction(this WritingSettings settings, string id, int place)
    {
        var list = settings.Actions.ToList();
        var old = list.FindIndex(a => a.Id == id);
        if (old < 0) return settings;
        var action = list[old];
        list.RemoveAt(old);
        list.Insert(Math.Clamp(place, 0, list.Count), action);
        return settings with { Actions = list };
    }

    public static WritingSettings SaveAction(this WritingSettings settings, WritingAction action)
    {
        var list = settings.Actions.ToList();
        var index = list.FindIndex(a => a.Id == action.Id);
        if (index >= 0) list[index] = action;
        else list.Add(action);
        return settings with { Actions = list };
    }

    /// <summary>Only custom actions can be removed; built-in actions always come back.</summary>
    public static WritingSettings RemoveAction(this WritingSettings settings, string id)
    {
        var list = settings.Actions.Where(a => !(a.Id == id && a.Builtin is null)).ToList();
        var updated = settings with { Actions = list };
        return updated with { Desk = updated.Desk with { PillActions = updated.PillPlaces() } };
    }

    public static (WritingSettings Settings, WritingAction? Copy) DuplicateAction(this WritingSettings settings, string id)
    {
        var list = settings.Actions.ToList();
        var index = list.FindIndex(a => a.Id == id);
        if (index < 0) return (settings, null);
        var copy = list[index] with
        {
            Id = Guid.NewGuid().ToString(),
            Name = $"{list[index].ShownName} copy"
        };
        list.Insert(index + 1, copy);
        return (settings with { Actions = list }, copy);
    }

    /// <summary>Where a row lands that is dragged by <paramref name="distance"/> from <paramref name="start"/>.</summary>
    public static (int Place, double Passed) Landing(int start, double distance, IReadOnlyList<double> heights)
    {
        var place = start;
        var passed = 0.0;
        if (distance > 0)
        {
            while (place + 1 < heights.Count && distance > passed + heights[place + 1] / 2.0)
            {
                place++;
                passed += heights[place];
            }
        }
        else
        {
            while (place > 0 && distance < passed - heights[place - 1] / 2.0)
            {
                place--;
                passed -= heights[place];
            }
        }
        return (place, passed);
    }
}
