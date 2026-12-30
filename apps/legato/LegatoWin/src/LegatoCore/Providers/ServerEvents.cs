using System.Text;

namespace LegatoCore.Providers;

public readonly record struct ServerEvent(string Name, string Data);

/// <summary>Reads server-sent events from pieces of any size: a piece can end inside a line or inside a character.</summary>
public sealed class ServerEventParser
{
    private readonly List<byte> _line = [];
    private bool _endedWithReturn;
    private bool _isFirstLine = true;
    private string _name = "";
    private readonly List<string> _data = [];

    public List<ServerEvent> Feed(ReadOnlySpan<byte> bytes)
    {
        var events = new List<ServerEvent>();
        foreach (var b in bytes)
        {
            var isSecondHalf = _endedWithReturn && b == 10;
            _endedWithReturn = b == 13;
            if (isSecondHalf) continue;
            if (b is 10 or 13)
            {
                if (Close() is { } ev) events.Add(ev);
            }
            else
            {
                _line.Add(b);
            }
        }
        return events;
    }

    private ServerEvent? Close()
    {
        var text = Encoding.UTF8.GetString(_line.ToArray());
        _line.Clear();
        if (_isFirstLine && text.Length > 0 && text[0] == '\uFEFF')
            text = text[1..];
        _isFirstLine = false;

        if (text.Length == 0)
        {
            ServerEvent? result = _data.Count == 0
                ? null
                : new ServerEvent(_name, string.Join('\n', _data));
            _name = "";
            _data.Clear();
            return result;
        }

        var colon = text.IndexOf(':');
        var field = colon >= 0 ? text[..colon] : text;
        var value = colon >= 0 ? text[(colon + 1)..] : "";
        if (value.Length > 0 && value[0] == ' ')
            value = value[1..];

        switch (field)
        {
            case "event":
                _name = value;
                break;
            case "data":
                _data.Add(value);
                break;
        }
        return null;
    }
}
