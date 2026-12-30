using System.Text;
using System.Text.Json;
using LegatoCore.Model;
using LegatoCore.Prompts;

namespace LegatoCore.Check;

/// <summary>One line or entry of a check answer.</summary>
public sealed record CheckEntry(int Number, CorrectionKind Kind, string Corrected, string Reason);

/// <summary>Reads the corrections out of an answer while it streams in.</summary>
public sealed class CheckAnswerReader
{
    private readonly AnswerFormat _format;
    private readonly IReadOnlyList<string> _sentences;
    private readonly LineAnswer _lines = new();
    private readonly ObjectAnswer _objects = new();

    public CheckAnswerReader(AnswerFormat format, IReadOnlyList<string> sentences)
    {
        _format = format;
        _sentences = sentences;
    }

    public List<CheckEntry> Add(string text)
    {
        var entries = new List<CheckEntry>();
        if (_format == AnswerFormat.Lines)
        {
            foreach (var line in _lines.Add(text))
            {
                if (ReadLine(line) is { } entry) entries.Add(entry);
            }
        }
        else
        {
            foreach (var obj in _objects.Add(text))
            {
                if (ReadObject(obj) is { } entry) entries.Add(entry);
            }
        }
        return entries;
    }

    /// <summary>The model stopped without a word. A right text has an "OK", or an empty list.</summary>
    public bool IsEmpty => _format == AnswerFormat.Lines && _lines.IsEmpty;

    /// <summary>The rest of the answer. Throws WritingProblemException(BadAnswer) when it was no answer to the question.</summary>
    public List<CheckEntry> End()
    {
        if (_format == AnswerFormat.Lines)
        {
            var entries = new List<CheckEntry>();
            foreach (var line in _lines.End())
            {
                if (ReadLine(line) is { } entry) entries.Add(entry);
            }
            if (!_lines.IsAnswer) throw WritingProblem.BadAnswer().ToException();
            return entries;
        }

        if (!_objects.IsWhole) throw WritingProblem.BadAnswer().ToException();
        return [];
    }

    private CheckEntry? ReadLine(string line)
    {
        var bar = line.IndexOf('|');
        if (bar < 0)
        {
            _lines.SawOther(line);
            return null;
        }

        var numChars = new StringBuilder();
        for (var i = 0; i < bar; i++)
        {
            var c = line[i];
            if (!char.IsWhiteSpace(c) && !"[]*#.-".Contains(c)) numChars.Append(c);
        }

        if (!int.TryParse(numChars.ToString(), out var number) || number < 1 || number > _sentences.Count)
        {
            _lines.SawOther(line);
            return null;
        }

        _lines.SawEntry();
        var fields = line[(bar + 1)..].Split('|').ToList();
        var old = _sentences[number - 1].Split('|');
        var kind = CorrectionKind.Mistake;

        if (fields.Count > 1 && (old.Length == 1 || ParseKind(old[0]) is null) && ParseKind(fields[0]) is { } named)
        {
            kind = named;
            fields.RemoveAt(0);
        }

        if (!(old.Length == 1 || fields.Count == old.Length + 1 || fields.Count == 1))
            return null;

        var own = Math.Min(old.Length, fields.Count);
        var corrected = string.Join('|', fields.Take(own)).Trim();
        var reason = string.Join('|', fields.Skip(own)).Trim();
        return new CheckEntry(number, kind, corrected, reason);
    }

    private static CheckEntry? ReadObject(JsonElement obj)
    {
        if (obj.ValueKind != JsonValueKind.Object) return null;
        if (!obj.TryGetProperty("at", out var atProp) || !atProp.TryGetInt32(out var number)) return null;
        if (!obj.TryGetProperty("corrected", out var corrProp) || corrProp.ValueKind != JsonValueKind.String) return null;
        var corrected = corrProp.GetString()!.Trim();
        var kind = obj.TryGetProperty("kind", out var kindProp) && kindProp.ValueKind == JsonValueKind.String
            ? ParseKind(kindProp.GetString()!) ?? CorrectionKind.Mistake
            : CorrectionKind.Mistake;
        var reason = obj.TryGetProperty("reason", out var reasonProp) && reasonProp.ValueKind == JsonValueKind.String
            ? reasonProp.GetString()!.Trim()
            : "";
        return new CheckEntry(number, kind, corrected, reason);
    }

    private static CorrectionKind? ParseKind(string text) => text.Trim().ToLowerInvariant() switch
    {
        "mistake" => CorrectionKind.Mistake,
        "clarity" => CorrectionKind.Clarity,
        _ => null
    };

    private sealed class LineAnswer
    {
        private string _rest = "";
        private bool _hasEntry;
        private bool _hasOK;
        private bool _hasOther;
        public bool IsEmpty { get; private set; } = true;
        public bool IsAnswer => _hasEntry || (_hasOK && !_hasOther);

        public List<string> Add(string text)
        {
            if (HasWords(text)) IsEmpty = false;
            _rest += text;
            var lines = new List<string>();
            while (true)
            {
                var idx = _rest.IndexOfAny(['\n', '\r']);
                if (idx < 0) break;
                var line = _rest[..idx];
                var next = idx + 1;
                if (_rest[idx] == '\r' && next < _rest.Length && _rest[next] == '\n') next++;
                _rest = _rest[next..];
                if (HasWords(line)) lines.Add(line);
            }
            return lines;
        }

        public List<string> End()
        {
            var last = _rest;
            _rest = "";
            return HasWords(last) ? [last] : [];
        }

        public void SawEntry() => _hasEntry = true;

        public void SawOther(string line)
        {
            var letters = new StringBuilder();
            foreach (var c in line)
            {
                if (char.IsLetter(c)) letters.Append(char.ToUpperInvariant(c));
            }
            var word = letters.ToString();
            if (word == "OK") _hasOK = true;
            else if (word.Length > 0) _hasOther = true;
        }

        private static bool HasWords(string line) => line.Any(c => !char.IsWhiteSpace(c) && c != '`');
    }

    /// <summary>The objects of the one list in a JSON answer, each as soon as it is whole.</summary>
    private sealed class ObjectAnswer
    {
        private readonly List<byte> _bytes = [];
        private int _place;
        private int _depth;
        private bool _isInString;
        private bool _isEscaped;
        private int _start;
        public bool IsWhole { get; private set; }

        public List<JsonElement> Add(string text)
        {
            _bytes.AddRange(Encoding.UTF8.GetBytes(text));
            var found = new List<JsonElement>();
            while (_place < _bytes.Count)
            {
                var b = _bytes[_place];
                if (_isEscaped)
                {
                    _isEscaped = false;
                }
                else if (_isInString)
                {
                    if (b == (byte)'\\') _isEscaped = true;
                    else if (b == (byte)'"') _isInString = false;
                }
                else
                {
                    switch (b)
                    {
                        case (byte)'"':
                            _isInString = true;
                            break;
                        case (byte)'{' or (byte)'[':
                            if (_depth == 2) _start = _place;
                            _depth++;
                            break;
                        case (byte)'}' or (byte)']':
                            _depth--;
                            if (_depth == 2)
                            {
                                var slice = _bytes.GetRange(_start, _place - _start + 1).ToArray();
                                try
                                {
                                    using var doc = JsonDocument.Parse(slice);
                                    found.Add(doc.RootElement.Clone());
                                }
                                catch
                                {
                                    // Ignore malformed item
                                }
                            }
                            if (_depth == 0) IsWhole = true;
                            break;
                    }
                }
                _place++;
            }
            return found;
        }
    }
}
