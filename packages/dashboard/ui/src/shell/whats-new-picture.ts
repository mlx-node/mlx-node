/** The example picture of the Images demo, drawn: a cabin by a lake, by day and by night. */
const LOOKS = {
  day: {
    sky: ['#8fc1e6', '#fbe6c6'],
    far: '#8ba6bb',
    near: '#5f8578',
    tree: '#2f5a49',
    shore: '#6f9060',
    lake: ['#a9cfe2', '#5b93b4'],
    wall: '#a8693f',
    side: '#8a5433',
    roof: '#5a3a2c',
    glass: '#dcecf3',
    orb: '<circle cx="248" cy="42" r="15" fill="#fff6dc"/>',
    glow: '',
  },
  night: {
    sky: ['#0c1533', '#43518a'],
    far: '#2c3a66',
    near: '#1d2c4b',
    tree: '#0f1d30',
    shore: '#1b2b3c',
    lake: ['#2b3a6c', '#101a3c'],
    wall: '#5b3a2c',
    side: '#422a22',
    roof: '#261b20',
    glass: '#ffd27a',
    orb: '<circle cx="248" cy="42" r="13" fill="#f4f1de"/><circle cx="254" cy="38" r="11" fill="#18234a"/>',
    glow:
      '<g fill="#fff"><circle cx="40" cy="22" r="1"/><circle cx="78" cy="40" r=".8"/><circle cx="112" cy="18" r="1.1"/><circle cx="150" cy="34" r=".8"/><circle cx="186" cy="16" r="1"/><circle cx="214" cy="52" r=".8"/><circle cx="290" cy="24" r="1"/><circle cx="302" cy="58" r=".8"/><circle cx="22" cy="54" r=".8"/></g>' +
      '<g fill="#ffd27a" opacity=".55"><path d="M96 134h9v22h-9z"/><path d="M114 134h9v16h-9z"/></g>',
  },
} as const;

/** A pine from its top, `h` high. */
function pine(x: number, y: number, h: number): string {
  const w = h * 0.24;
  return `M${x} ${y}l${w} ${h * 0.5}h${-w * 0.4}l${w * 0.7} ${h * 0.5}h${-w * 2.6}l${w * 0.7} ${-h * 0.5}h${-w * 0.4}z`;
}

const PINES = [
  pine(20, 62, 66),
  pine(42, 74, 54),
  pine(62, 66, 62),
  pine(168, 70, 58),
  pine(188, 80, 48),
  pine(282, 76, 52),
  pine(304, 64, 64),
].join('');

/** The picture as a data URL; `blur` is how far from clear an early step's preview is. */
export function cabin(look: keyof typeof LOOKS, blur: number): string {
  const c = LOOKS[look];
  const svg =
    '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 320 180">' +
    `<defs><linearGradient id="s" x2="0" y2="1"><stop stop-color="${c.sky[0]}"/><stop offset="1" stop-color="${c.sky[1]}"/></linearGradient>` +
    `<linearGradient id="l" x2="0" y2="1"><stop stop-color="${c.lake[0]}"/><stop offset="1" stop-color="${c.lake[1]}"/></linearGradient>` +
    `<filter id="b" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="${blur}"/></filter></defs>` +
    `<g${blur > 0 ? ' filter="url(#b)"' : ''}><path d="M0 0h320v180H0z" fill="url(#s)"/>${c.orb}` +
    `<path d="M0 108 46 66l26 24 44-50 48 54 30-26 42 38 34-30 50 46v20H0z" fill="${c.far}"/>` +
    `<path d="M0 118c40-16 80-18 130-8s130 4 190-10v34H0z" fill="${c.near}"/>` +
    `<path d="${PINES}" fill="${c.tree}"/>` +
    `<path d="M0 126h320v10H0z" fill="${c.shore}"/><path d="M0 132h320v48H0z" fill="url(#l)"/>` +
    `<path d="M84 100h46v32H84z" fill="${c.wall}"/><path d="M130 100h16v32h-16z" fill="${c.side}"/>` +
    `<path d="m78 102 14-22h44l14 22z" fill="${c.roof}"/><path d="M120 74h7v12h-7z" fill="${c.side}"/>` +
    `<path d="M96 110h9v10h-9zM114 110h9v10h-9z" fill="${c.glass}"/>` +
    `<path d="M84 132h62l-6 18H90z" fill="${c.wall}" opacity=".28"/>${c.glow}` +
    '<g stroke="#fff" stroke-linecap="round" opacity=".28"><path d="M30 148h44M176 144h58M214 158h66M60 166h50M150 170h36"/></g></g></svg>';
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}
