namespace LegatoCore.Shared;

/// <summary>One short sentence for each of the 34 languages that Legato offers, to hear a voice.</summary>
public static class VoiceSamples
{
    public static IReadOnlyDictionary<string, string> All { get; } = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["ar"] = "تغادر العبّارة في التاسعة، والريح قوية على السطح.",
        ["bg"] = "Фериботът тръгва в девет, а на палубата духа силен вятър.",
        ["ca"] = "El ferri surt a les nou, i a coberta fa molt de vent.",
        ["cs"] = "Trajekt odjíždí v devět a na palubě fouká silný vítr.",
        ["da"] = "Færgen sejler klokken ni, og det blæser meget på dækket.",
        ["de"] = "Die Fähre fährt um neun ab, und auf dem Deck weht ein starker Wind.",
        ["el"] = "Το πλοίο φεύγει στις εννέα και στο κατάστρωμα φυσάει πολύ.",
        ["en"] = "The ferry leaves at nine, and the wind is strong on the deck.",
        ["es"] = "El ferri sale a las nueve y en la cubierta hace mucho viento.",
        ["fi"] = "Lautta lähtee yhdeksältä, ja kannella tuulee kovaa.",
        ["fr"] = "Le ferry part à neuf heures, et le vent est fort sur le pont.",
        ["he"] = "המעבורת יוצאת בתשע, והרוח חזקה על הסיפון.",
        ["hi"] = "नौका नौ बजे चलती है, और डेक पर तेज़ हवा है।",
        ["hr"] = "Trajekt polazi u devet, a na palubi puše jak vjetar.",
        ["hu"] = "A komp kilenckor indul, és a fedélzeten erős a szél.",
        ["id"] = "Feri berangkat pukul sembilan, dan angin di dek sangat kencang.",
        ["it"] = "Il traghetto parte alle nove e sul ponte tira un forte vento.",
        ["ja"] = "フェリーは九時に出ます。デッキは風が強いです。",
        ["ko"] = "페리는 아홉 시에 출발하고, 갑판에는 바람이 많이 붑니다.",
        ["ms"] = "Feri bertolak pada pukul sembilan, dan angin di geladak kuat.",
        ["nb"] = "Fergen går klokken ni, og det blåser kraftig på dekk.",
        ["nl"] = "De veerboot vertrekt om negen uur, en op het dek staat veel wind.",
        ["pl"] = "Prom odpływa o dziewiątej, a na pokładzie mocno wieje.",
        ["pt"] = "O barco sai às nove, e o vento está forte no convés.",
        ["ro"] = "Feribotul pleacă la nouă, iar pe punte bate un vânt puternic.",
        ["ru"] = "Паром отходит в девять, и на палубе сильный ветер.",
        ["sk"] = "Trajekt odchádza o deviatej a na palube fúka silný vietor.",
        ["sv"] = "Färjan går klockan nio, och det blåser hårt på däck.",
        ["th"] = "เรือเฟอร์รี่ออกตอนเก้าโมง และลมบนดาดฟ้าแรงมาก",
        ["tr"] = "Feribot dokuzda kalkıyor ve güvertede kuvvetli rüzgâr var.",
        ["uk"] = "Пором відходить о дев'ятій, а на палубі сильний вітер.",
        ["vi"] = "Phà rời bến lúc chín giờ, và gió trên boong rất mạnh.",
        ["zh-Hans"] = "渡轮九点开船，甲板上风很大。",
        ["zh-Hant"] = "渡輪九點開船，甲板上風很大。"
    };

    /// <summary>English for a language without a sample sentence.</summary>
    public static string Text(string key) => All.TryGetValue(key, out var text) ? text : All["en"];
}
