/// The words and the marks of a language that is made of words, strings, numbers and comments.
struct Grammar: Sendable {
  var keywords: Set<String> = []
  var constants: Set<String> = []
  var types: Set<String> = []
  /// The words before the name of a function or of a type.
  var functionWords: Set<String> = []
  var typeWords: Set<String> = []
  var lineComment: String? = "//"
  var blockComment: (open: String, close: String)? = ("/*", "*/")
  var commentsNest = false
  var ignoresCase = false
  /// `Name` is a type.
  var hasCapitalTypes = true
  /// `NAME` is a constant.
  var hasCapitalConstants = false
  /// `@name` is colored as this.
  var at: CodeRole?
  /// `#name` is a keyword.
  var hasDirectives = false
  var hasRegex = false
  /// Names before a colon in an object are keys.
  var hasObjects = false
  var hasTags = false

  static func of(_ language: CodeLanguage) -> Grammar? { all[language] }

  private static let all: [CodeLanguage: Grammar] = {
    var script = Grammar(
      keywords: words(
        """
        async await break case catch class const constructor continue debugger default delete do else export extends
        finally for from function get if import in instanceof let new of return set static super switch this throw try
        typeof var void while with yield as satisfies
        """),
      constants: words("true false null undefined NaN Infinity"), functionWords: ["function"],
      typeWords: ["class", "extends", "new"], at: .function, hasRegex: true, hasObjects: true, hasTags: true)
    var typed = script
    typed.keywords.formUnion(
      words(
        """
        abstract accessor asserts declare enum implements infer interface is keyof module namespace out override private
        protected public readonly type unique
        """))
    typed.types = words("string number boolean any unknown never object symbol bigint")
    typed.typeWords.formUnion(["interface", "type", "enum", "implements", "namespace"])
    let tsx = typed
    typed.hasTags = false
    script.hasCapitalTypes = true

    let json = Grammar(constants: words("true false null Infinity NaN"), hasCapitalTypes: false)

    let c = Grammar(
      keywords: words(
        """
        auto break case const continue default do else enum extern for goto if inline register restrict return sizeof
        static struct switch typedef union volatile while alignas alignof and asm catch class concept consteval
        constexpr constinit const_cast co_await co_return co_yield decltype delete dynamic_cast explicit export final
        friend mutable namespace new noexcept not operator or override private protected public reinterpret_cast
        requires static_assert static_cast template this thread_local throw try typeid typename using virtual in
        """),
      constants: words("true false nullptr NULL nil YES NO"),
      types: words(
        """
        bool char double float int long short signed unsigned void wchar_t size_t ssize_t ptrdiff_t intptr_t uintptr_t
        int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t char8_t char16_t char32_t id BOOL NSInteger
        NSUInteger CGFloat instancetype
        """),
      typeWords: ["class", "struct", "enum", "union", "namespace", "typename"], at: .keyword, hasDirectives: true)

    return [
      .typescript: typed, .tsx: tsx, .javascript: script, .jsx: script, .json: json, .jsonc: json,
      .c: c, .cpp: c, .objc: c,
      .python: Grammar(
        keywords: words(
          """
          and as assert async await break case class continue def del elif else except finally for from global if import
          in is lambda match nonlocal not or pass raise return try while with yield
          """),
        constants: words("True False None Ellipsis NotImplemented __name__ __file__ __debug__"),
        types: words("bool bytearray bytes complex dict float frozenset int list object set slice str tuple type"),
        functionWords: ["def"], typeWords: ["class"], lineComment: "#", blockComment: nil, hasCapitalTypes: false,
        hasCapitalConstants: true, at: .function),
      .rust: Grammar(
        keywords: words(
          """
          as async await break const continue crate dyn else enum extern fn for if impl in let loop macro_rules match
          mod move mut pub ref return static struct super trait type union unsafe use where while yield
          """),
        constants: words("true false"),
        types: words("bool char f32 f64 i8 i16 i32 i64 i128 isize str u8 u16 u32 u64 u128 usize"),
        functionWords: ["fn"], typeWords: ["struct", "enum", "trait", "union", "type", "mod"], commentsNest: true, hasCapitalConstants: true),
      .go: Grammar(
        keywords: words(
          """
          break case chan const continue default defer else fallthrough for func go goto if import interface map package
          range return select struct switch type var
          """),
        constants: words("true false nil iota"),
        types: words(
          """
          any bool byte comparable complex64 complex128 error float32 float64 int int8 int16 int32 int64 rune string
          uint uint8 uint16 uint32 uint64 uintptr
          """), functionWords: ["func"], typeWords: ["type", "package"]),
      .sql: Grammar(
        keywords: words(
          """
          add all alter analyze and as asc autoincrement auto_increment begin between bigint bigserial binary bit blob
          boolean by bytea cascade case cast char check collate column commit conflict constraint create cross
          current_date current_time current_timestamp database date datetime dec decimal declare default delete desc
          describe distinct do double drop else end engine enum except exists explain extract false filter float
          following for foreign from full function generated grant group having identity if ilike in index inner insert
          int integer intersect interval into is join json jsonb key language lateral left like limit materialized merge
          natural not nothing null nulls numeric offset on only or order outer over partition precision preceding
          primary procedure real recursive references replace returning returns revoke right rollback row rows schema
          select sequence serial set smallint some table temp temporary text then time timestamp timestamptz tinyint to
          transaction trigger true truncate unbounded union unique update use using uuid values varchar varying view
          virtual when where window with within without zone
          """),
        lineComment: "--", ignoresCase: true, hasCapitalTypes: false),
      .swift: Grammar(
        keywords: words(
          """
          actor any as associatedtype async await borrowing break case catch class consuming continue convenience
          default defer deinit didSet do dynamic else enum extension fallthrough fileprivate final for func get guard if
          import in indirect infix init inout internal is isolated lazy let macro mutating nonisolated nonmutating open
          operator optional override package postfix precedencegroup prefix private protocol public repeat required
          rethrows return sending set some static struct subscript super switch throw throws try typealias unowned
          unsafe var weak where while willSet
          """),
        constants: words("true false nil"), functionWords: ["func", "macro"],
        typeWords: ["class", "struct", "enum", "protocol", "extension", "actor", "typealias", "associatedtype", "import"],
        commentsNest: true, at: .keyword, hasDirectives: true),
      .java: Grammar(
        keywords: words(
          """
          abstract assert break case catch class const continue default do else enum exports extends final finally for
          goto if implements import instanceof interface module native new non-sealed package permits private protected
          public record requires return sealed static strictfp super switch synchronized this throw throws transient try
          var volatile when while with yield
          """),
        constants: words("true false null"), types: words("boolean byte char double float int long short void"),
        typeWords: ["class", "interface", "enum", "record", "extends", "implements"], at: .function),
      .kotlin: Grammar(
        keywords: words(
          """
          abstract actual annotation as break by catch class companion const constructor continue crossinline data do
          else enum expect external final finally for fun get if import in infix init inline inner interface internal is
          lateinit noinline object open operator out override package private protected public reified return sealed set
          super suspend tailrec this throw try typealias val value var vararg when where while
          """),
        constants: words("true false null"), functionWords: ["fun"], typeWords: ["class", "interface", "object"],
        commentsNest: true, at: .function),
      .csharp: Grammar(
        keywords: words(
          """
          abstract as async await base break case catch checked class const continue default delegate do else enum event
          explicit extern file finally fixed for foreach from get global goto group if implicit in init interface
          internal into is join let lock nameof namespace new not on operator or and orderby out override params partial
          private protected public readonly record ref remove required return scoped sealed select set sizeof stackalloc
          static struct switch this throw try typeof unchecked unsafe using value var virtual volatile when where while
          with yield bool byte char decimal double dynamic float int long nint nuint object sbyte short string uint
          ulong ushort void
          """),
        constants: words("true false null"),
        typeWords: ["class", "interface", "struct", "enum", "record", "namespace"], hasDirectives: true),
      .zig: Grammar(
        keywords: words(
          """
          addrspace align allowzero and anyframe anytype asm async await break callconv catch comptime const continue
          defer else enum errdefer error export extern fn for if inline linksection noalias noinline nosuspend opaque or
          orelse packed pub resume return struct suspend switch test threadlocal try union unreachable usingnamespace
          var volatile while
          """),
        constants: words("true false null undefined"),
        types: words(
          """
          anyerror anyopaque bool c_char c_int c_long c_short c_uint c_ulong c_ushort comptime_float comptime_int f16
          f32 f64 f80 f128 i8 i16 i32 i64 i128 isize noreturn type u1 u2 u3 u4 u5 u6 u7 u8 u16 u32 u64 u128 usize void
          """), functionWords: ["fn"], blockComment: nil, at: .function),
      .powershell: Grammar(
        keywords: words(
          """
          begin break catch class continue data do dynamicparam else elseif end enum exit filter finally for foreach
          from function if in param process return switch throw trap try until using while
          """), types: words("string int long double bool switch object array hashtable datetime void"),
        functionWords: ["function", "filter"], typeWords: ["class", "enum"], lineComment: "#",
        blockComment: ("<#", "#>"), ignoresCase: true, hasCapitalTypes: false),
      .cmake: Grammar(
        keywords: words(
          """
          if elseif else endif foreach endforeach while endwhile function endfunction macro endmacro return break
          continue block endblock and or not defined exists strequal matches less greater equal version_less
          version_greater version_equal in lists items
          """),
        constants: words("on off true false public private interface required static shared module cache string bool path"),
        lineComment: "#", blockComment: ("#[[", "]]"), ignoresCase: true, hasCapitalTypes: false),
    ]
  }()

  private static func words(_ text: String) -> Set<String> {
    Set(text.split { $0 == " " || $0 == "\n" }.map(String.init))
  }
}
