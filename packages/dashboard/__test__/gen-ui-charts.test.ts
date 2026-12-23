/**
 * The numbers behind the chart parts of generated views (`ui/src/components/arc-x/{share-bar,radar-chart,funnel-chart,
 * flow-chart,ring-dial}`). The iPhone app runs the same steps and has the same cases, so both draw one picture: a number
 * changed here changes there too.
 */

import { describe, expect, it } from 'vite-plus/test';

import { percentOf, percentText } from '../ui/src/components/arc-x/chart/percent.js';
import { stepKey } from '../ui/src/components/arc-x/chart/step-key.js';
import {
  type FlowLink,
  type FlowNode,
  flowColumns,
  flowHeight,
  flowMarks,
  flowSlots,
  isDense,
  nodeValues,
  ribbonPath,
  traceFlow,
} from '../ui/src/components/arc-x/flow-chart/flow-layout.js';
import {
  funnelShares,
  funnelSteps,
  isLevel,
  thicknessAt,
  uprightArea,
} from '../ui/src/components/arc-x/funnel-chart/funnel.js';
import {
  labelPoint,
  labelRoom,
  labelSide,
  labelTop,
  nearestAxis,
  radarBox,
  radarShares,
  webSize,
} from '../ui/src/components/arc-x/radar-chart/radar.js';
import { ringArc, ringBands, ringShare } from '../ui/src/components/arc-x/ring-dial/rings.js';
import {
  shareAt,
  shareEdges,
  shareLabel,
  shareTexts,
  shareWidths,
  sharesOf,
} from '../ui/src/components/arc-x/share-bar/share.js';

/** To a thousandth, so a list of numbers reads as in the design. */
const round = (value: number): number => Math.round(value * 1000) / 1000 + 0;

describe('percent text', () => {
  it.each([
    [0, '0%'],
    [0.03, '<0.1%'],
    [0.05, '0.1%'],
    [3, '3%'],
    [3.4, '3.4%'],
    [9.94, '9.9%'],
    [9.96, '10%'],
    [42.4, '42%'],
    [42.5, '43%'],
    [99.4, '99%'],
    [99.5, '>99%'],
    [99.7, '>99%'],
    [100, '100%'],
    [112, '112%'],
    [1234.5, '1,235%'],
    [-3, '0%'],
    [Number.NaN, '0%'],
  ])('%d is %s', (percent, text) => {
    expect(percentText(percent)).toBe(text);
  });

  it('reads a division that is almost whole as whole', () => {
    expect(percentText(percentOf(0.3, 0.1 + 0.2))).toBe('100%');
  });

  it('has no percent of nothing', () => {
    expect(percentOf(5, 0)).toBe(0);
  });
});

describe('share', () => {
  const uneven = sharesOf([1500, 1200, 800, 700]);

  it('writes whole percents when all are whole', () => {
    expect(shareTexts(sharesOf([1500, 800, 1200, 1500]))).toEqual(['30%', '16%', '24%', '30%']);
  });

  it('writes one decimal for all when one is not whole', () => {
    expect(shareTexts(uneven)).toEqual(['35.7%', '28.6%', '19.0%', '16.7%']);
  });

  it('names a share too thin to round, and counts null and less than 0 as nothing', () => {
    expect(shareTexts(sharesOf([31240, 3, null, -4]))).toEqual(['100.0%', '<0.1%', '0%', '0%']);
    expect(shareTexts(sharesOf([0, null, -4]))).toEqual(['0%', '0%', '0%']);
  });

  it('gives a picked part 4.5% more, taken from the others in proportion', () => {
    expect(shareWidths(uneven, 1, 0).map(round)).toEqual([0.335, 0.331, 0.178, 0.156]);
    expect(shareWidths(uneven, null, 0)).toEqual(uneven);
  });

  it('opens a thin part for its label, up to 42% of the bar', () => {
    expect(shareWidths(uneven, 3, 0.3).map(round)).toEqual([0.3, 0.24, 0.16, 0.3]);
    expect(shareWidths([0.99, 0.01], 1, 0.8).map(round)).toEqual([0.58, 0.42]);
  });

  it('leaves a full part alone', () => {
    expect(shareWidths([1, 0], 0, 0.3)).toEqual([1, 0]);
  });

  it('finds the part at a place, and no part of 0', () => {
    expect(shareEdges([0.5, 0, 0.5])).toEqual([
      [0, 0.5],
      [0.5, 0.5],
      [0.5, 1],
    ]);
    expect(shareAt([0.5, 0, 0.5], 0.2)).toBe(0);
    expect(shareAt([0.5, 0, 0.5], 0.5)).toBe(2);
    expect(shareAt([0.5, 0, 0.5], 1)).toBeNull();
  });

  it('labels a part by its width: name and share from their text + 30, the share from its text + 26', () => {
    expect([90, 89, 56, 55, 0].map((px) => shareLabel(px, 30, 30))).toEqual(['full', 'short', 'short', 'none', 'none']);
  });
});

describe('radar', () => {
  it('keeps 46 to 84 px for the longest word of the side labels', () => {
    expect([0, 36, 37, 60, 74, 90].map(labelRoom)).toEqual([46, 46, 47, 70, 84, 84]);
  });

  it('draws a web of 140 to 240 px', () => {
    expect(webSize(660, 84)).toBe(240);
    expect(webSize(308, 46)).toBe(216);
    expect(webSize(308, 84)).toBe(140);
    expect(webSize(200, 84)).toBe(140);
  });

  it('has 40 px over and under the web, and ends under the lowest point', () => {
    const lines = (count: number): number[] => Array.from({ length: count }, () => 14);
    expect(radarBox(120, lines(8))).toEqual({ center: 160, height: 320 });
    expect(radarBox(120, lines(5))).toEqual({ center: 160, height: 298 });
    expect(radarBox(120, lines(3))).toEqual({ center: 160, height: 261 });
  });

  it('is higher for a top and a bottom label of three lines', () => {
    expect(radarBox(120, [42, 14, 14, 14, 42, 14, 14, 14])).toEqual({ center: 174, height: 348 });
  });

  it('sets a label 10 px beside the axis, or 12 px over and under it', () => {
    expect([0, 1, 2, 4, 6].map((axis) => labelSide(axis, 8))).toEqual(['middle', 'start', 'start', 'middle', 'end']);
    expect(round(labelPoint(2, 8, 120).x)).toBe(130);
    expect([0, 2, 4].map((axis) => round(labelTop(axis, 8, 120, 28)))).toEqual([-160, -14, 132]);
  });

  it('holds values in 0 to the max', () => {
    expect(radarShares([5, 12, -1, null], 10)).toEqual([0.5, 1, 0, 0]);
    expect(radarShares([5], 0)).toEqual([0]);
  });

  it('picks the axis nearest to the angle, and none near the center', () => {
    expect(nearestAxis(0, -50, 5, 100)).toBe(0);
    expect(nearestAxis(50, 0, 8, 100)).toBe(2);
    expect(nearestAxis(-5, -50, 8, 100)).toBe(0);
    expect(nearestAxis(5, 5, 8, 100)).toBeNull();
  });
});

describe('funnel', () => {
  it('is level from 420 px and 96 px for each stage', () => {
    expect([isLevel(660, 6), isLevel(660, 7), isLevel(420, 4), isLevel(419, 2)]).toEqual([true, false, true, false]);
  });

  it('gives the upright band 44% of the width, 120 to 220 px', () => {
    expect([200, 308, 660].map((width) => round(uprightArea(width)))).toEqual([120, 135.52, 220]);
  });

  it('is flat across a stage and eased between two, 8 px free at the thickest, 2 px at 0', () => {
    const shares = funnelShares([420, 210, 100, 0]);
    expect(shares.map(round)).toEqual([1, 0.5, 0.238, 0]);
    const at = (s: number): number => round(thicknessAt(shares, s, 400, 200));
    expect([0, 50, 76, 100, 120, 150, 200, 300, 400].map(at)).toEqual([
      184, 184, 184, 138, 92.468, 92, 67.905, 21.905, 2,
    ]);
  });

  it('keeps a line of 2 px when all is 0', () => {
    expect(thicknessAt(funnelShares([0, 0]), 10, 400, 200)).toBe(2);
  });

  it('says the share of the first stage, of the stage before, and what was lost or gained', () => {
    expect(funnelSteps([48200, 12350, 4200, 4700, 4700, 0, 5])).toEqual([
      { ofFirst: '100%', ofBefore: null, change: null },
      { ofFirst: '26%', ofBefore: '26%', change: { text: '74%', up: false } },
      { ofFirst: '8.7%', ofBefore: '34%', change: { text: '66%', up: false } },
      { ofFirst: '9.8%', ofBefore: '112%', change: { text: '12%', up: true } },
      { ofFirst: '9.8%', ofBefore: '100%', change: null },
      { ofFirst: '0%', ofBefore: '0%', change: { text: '100%', up: false } },
      { ofFirst: '<0.1%', ofBefore: null, change: null },
    ]);
  });

  it('has no shares when the first stage is 0', () => {
    expect(funnelSteps([0, 5])).toEqual([
      { ofFirst: null, ofBefore: null, change: null },
      { ofFirst: null, ofBefore: null, change: null },
    ]);
  });
});

describe('flow', () => {
  const names = ['Salary', 'Freelance', 'Budget', 'Rent', 'Food', 'Savings', 'Other'];
  const nodes: FlowNode[] = names.map((name, i) => ({ name, column: i < 2 ? 0 : i === 2 ? 1 : 2 }));
  const links: FlowLink[] = [
    { from: 0, to: 2, value: 4000 },
    { from: 1, to: 2, value: 1000 },
    { from: 2, to: 3, value: 1500 },
    { from: 2, to: 4, value: 800 },
    { from: 2, to: 5, value: 1200 },
    { from: 2, to: 6, value: 1500 },
  ];
  const values = nodeValues(nodes.length, links);
  const labels = names.map(() => 30);
  const { scale, slots } = flowSlots(nodes, links, labels, 220);

  it('takes the larger of what comes in and what goes out', () => {
    expect(values).toEqual([4000, 1000, 5000, 1500, 800, 1200, 1500]);
  });

  it('finds the largest scale that fits: four slots of value x scale + 14 in 220 px', () => {
    expect(scale).toBeCloseTo(0.0328, 7);
    expect(5000 * scale + 4 * 14).toBeLessThanOrEqual(220);
  });

  it('places the slots of a small budget', () => {
    expect(slots.map((slot) => [round(slot.top), round(slot.height)])).toEqual([
      [28, 145.2],
      [173.2, 46.8],
      [25.367, 178],
      [0, 63.2],
      [63.2, 40.24],
      [103.44, 53.36],
      [156.8, 63.2],
    ]);
  });

  it('sets the bars in the middle of their slots and the ribbons on the bars', () => {
    const { bars, ribbons } = flowMarks(links, slots, scale, values);
    expect(bars.map((bar) => [round(bar.top), round(bar.height)])).toEqual([
      [35, 131.2],
      [180.2, 32.8],
      [32.367, 164],
      [7, 49.2],
      [70.2, 26.24],
      [110.44, 39.36],
      [163.8, 49.2],
    ]);
    expect(ribbons.map((ribbon) => [round(ribbon.from), round(ribbon.to), round(ribbon.height)])).toEqual([
      [35, 32.367, 131.2],
      [180.2, 163.567, 32.8],
      [32.367, 7, 49.2],
      [81.567, 70.2, 26.24],
      [107.807, 110.44, 39.36],
      [147.167, 163.8, 49.2],
    ]);
  });

  it('keeps a bar of 2 px and a ribbon of 1 px for a value next to nothing', () => {
    const thin: FlowLink[] = [
      { from: 0, to: 2, value: 1_000_000 },
      { from: 1, to: 2, value: 1 },
    ];
    const three = nodes.slice(0, 3);
    const layout = flowSlots(three, thin, [30, 30, 30], 220);
    const { bars, ribbons } = flowMarks(thin, layout.slots, layout.scale, nodeValues(3, thin));
    expect(bars[1].height).toBe(2);
    expect(ribbons[1].height).toBe(1);
  });

  it('gives the free width to the space between the columns, and is wider than its card when it must be', () => {
    const widths = [40, 50, 41, 41, 34, 44, 41];
    expect(flowColumns(nodes, widths, 660)).toEqual({ x: [0, 304, 599], width: 660 });
    expect(flowColumns(nodes, widths, 200)).toEqual({ x: [0, 83, 157], width: 218 });
  });

  it('takes its height from the labels: 220 px, or 1.25 times the column that needs most', () => {
    const column = (count: number): FlowNode[] =>
      Array.from({ length: count }, (_, i) => ({ name: `${i}`, column: 0 }));
    expect(flowHeight(nodes, labels)).toBe(220);
    expect(flowHeight(column(8), Array<number>(8).fill(30))).toBe(340);
    expect(flowHeight(column(23), Array<number>(23).fill(16))).toBe(575);
    expect([isDense(column(8)), isDense(column(9))]).toEqual([false, true]);
  });

  it('draws a ribbon with its handles in the middle', () => {
    expect(ribbonPath(10, 331, 14, 28, 131.2)).toBe(
      'M10 14C170.5 14 170.5 28 331 28L331 159.2C170.5 159.2 170.5 145.2 10 145.2Z',
    );
  });

  it('traces the share of a picked name through the whole way', () => {
    const rent = traceFlow(nodes, links, { kind: 'node', index: 3 });
    expect(rent.links.map(round)).toEqual([0.3, 0.3, 1, 0, 0, 0]);
    expect(rent.nodes.map(round)).toEqual([0.3, 0.3, 0.3, 1, 0, 0, 0]);
    const salary = traceFlow(nodes, links, { kind: 'node', index: 0 });
    expect(salary.links.map(round)).toEqual([1, 0, 0.8, 0.8, 0.8, 0.8]);
    expect(salary.nodes.map(round)).toEqual([1, 0, 0.8, 0.8, 0.8, 0.8, 0.8]);
  });

  it('gives a picked name no more than it brought when more goes out than came in', () => {
    const chain = nodes.slice(0, 3).map((node, column) => ({ ...node, column }));
    const uneven = [
      { ...links[0]!, from: 0, to: 1, value: 60 },
      { ...links[1]!, from: 1, to: 2, value: 100 },
    ];
    expect(traceFlow(chain, uneven, { kind: 'node', index: 0 })).toEqual({ links: [1, 0.6], nodes: [1, 0.6, 0.6] });
    expect(traceFlow(chain, uneven, { kind: 'node', index: 2 })).toEqual({ links: [1, 1], nodes: [1, 1, 1] });
  });

  it('traces a picked ribbon both ways', () => {
    const freelance = traceFlow(nodes, links, { kind: 'link', index: 1 });
    expect(freelance.links.map(round)).toEqual([0, 1, 0.2, 0.2, 0.2, 0.2]);
    expect(freelance.nodes.map(round)).toEqual([0, 1, 0.2, 0.2, 0.2, 0.2, 0.2]);
    expect(traceFlow(nodes, links, null).links).toEqual([0, 0, 0, 0, 0, 0]);
  });
});

describe('rings', () => {
  it('sets the ticks of each ring', () => {
    expect(ringBands(3)).toEqual([
      { outer: 106, inner: 93, middle: 99.5, ticks: 56 },
      { outer: 86, inner: 73, middle: 79.5, ticks: 44 },
      { outer: 66, inner: 53, middle: 59.5, ticks: 32 },
    ]);
    expect(ringBands(4).map((band) => band.ticks)).toEqual([56, 48, 36, 28]);
  });

  it('closes the arc first, then starts the second lap', () => {
    const arc = (share: number): number[] => {
      const drawn = ringArc(share);
      return [drawn.arc, drawn.lap, drawn.turn].map(round);
    };
    expect([0, 0.43, 1, 1.12, 2.3].map(arc)).toEqual([
      [0, 0, 0],
      [0.43, 0, 154.8],
      [1, 0, 0],
      [1, 0.12, 43.2],
      [1, 1, 108],
    ]);
  });

  it('hides the marker at half a percent and less', () => {
    expect([0, 0.005, 0.006].map((share) => ringArc(share).marked)).toEqual([false, false, true]);
  });

  it('has no share without a value or a goal', () => {
    expect([ringShare(null, 8), ringShare(5, 0), ringShare(-1, 8), ringShare(6, 8)]).toEqual([0, 0, 0, 0.75]);
  });
});

describe('keys', () => {
  it('steps through the marks and holds at the ends', () => {
    expect(stepKey('ArrowRight', null, 4)).toBe(0);
    expect(stepKey('ArrowRight', 1, 4)).toBe(2);
    expect(stepKey('ArrowRight', 3, 4)).toBe(3);
    expect(stepKey('ArrowLeft', 0, 4)).toBe(0);
    expect([stepKey('Home', 2, 4), stepKey('End', 0, 4)]).toEqual([0, 3]);
  });

  it('goes around when the marks are a circle', () => {
    expect(stepKey('ArrowRight', 3, 4, true)).toBe(0);
    expect(stepKey('ArrowLeft', 0, 4, true)).toBe(3);
  });

  it('lets go with Escape, and leaves every other key to the page', () => {
    expect(stepKey('Escape', 2, 4)).toBeNull();
    expect(stepKey('Escape', null, 4)).toBeUndefined();
    expect(stepKey('Tab', 2, 4)).toBeUndefined();
    expect(stepKey('End', null, 0)).toBeUndefined();
  });
});
