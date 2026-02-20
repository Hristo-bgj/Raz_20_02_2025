import React, { useState, useEffect, useRef, useMemo } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI, Type } from "@google/genai";
import { 
  Calculator, 
  Settings, 
  Trash2, 
  RotateCw, 
  Sparkles, 
  AlertCircle,
  Scissors,
  Box,
  Layers,
  Upload,
  FileSpreadsheet,
  Filter,
  Package,
  Cpu,
  AlertTriangle,
  ArrowRight,
  ArrowDown,
  Download,
  FileText,
  RefreshCw
} from 'lucide-react';

// --- Types ---

interface FreeRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Part {
  id: string;
  w: number;
  h: number;
  label: string;
  allowRotate: boolean;
  qty: number;
  baseQty: number;
  product: string;
  material?: string;
}

interface PlacedPart {
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  rotated: boolean;
  originalId: string;
}

interface Stock {
    id: string;
    w: number;
    h: number;
    qty: number;
    label: string;
    material?: string;
}

interface SheetResult {
  stockId: string;
  w: number;
  h: number;
  parts: PlacedPart[];
  waste: number;
  efficiency: number;
  material: string;
  cutDirection?: 'Horizontal' | 'Vertical' | 'Mixed';
  strategyUsed?: string;
}

interface OptimizationResult {
    sheets: SheetResult[];
    totalParts: number;
    placedPartsCount: number;
    totalWaste: number;
    avgEfficiency: number;
    strategyName: string;
    missingParts: number;
    debugLog: string;
}

// --- Strategies & Helpers ---

// Helper: 1D Line Solver (Knapsack Approximation) for Width
function solveLineBestFit(
    candidates: { w: number, part: Part, rotated: boolean, originalIdx: number }[], 
    maxLength: number, 
    kerf: number
): { indices: number[], filledLen: number } {
    const sorted = [...candidates].sort((a,b) => b.w - a.w);
    let currentLen = 0;
    let currentIndices: number[] = [];
    
    for (const item of sorted) {
        const gap = currentLen === 0 ? 0 : kerf;
        if (currentLen + gap + item.w <= maxLength) {
            currentLen += gap + item.w;
            currentIndices.push(item.originalIdx);
        }
    }
    return { indices: currentIndices, filledLen: currentLen };
}

// Helper: Vertical Knapsack Solver for Height
// Supports 'asc', 'desc', 'random' modes to find tight fits like 488+488+806
function solveVerticalKnapsack(
    stockH: number, 
    stockW: number, 
    parts: Part[], 
    kerf: number,
    sortMode: 'asc' | 'desc' | 'random' = 'desc'
): number[] {
    const demandMap = new Map<number, number>(); 
    
    parts.forEach(p => {
        demandMap.set(p.h, (demandMap.get(p.h) || 0) + p.w);
        if (p.allowRotate) {
             demandMap.set(p.w, (demandMap.get(p.w) || 0) + p.h);
        }
    });

    let uniqueHeights = Array.from(demandMap.keys())
        .filter(h => h <= stockH && h > 10);
    
    if (sortMode === 'random') {
        uniqueHeights.sort(() => Math.random() - 0.5);
    } else if (sortMode === 'asc') {
        uniqueHeights.sort((a,b) => a-b); // Smallest first (488, 488, 806)
    } else {
        uniqueHeights.sort((a,b) => b-a); // Largest first
    }

    let bestSolution: number[] = [];
    let bestFillRate = -1;

    // Significantly increased search depth to find deep combinations
    const MAX_SEARCH_STEPS = 50000;
    let steps = 0;

    function search(currentH: number, currentStrips: number[], usedDemand: Map<number, number>) {
        steps++;
        if (steps > MAX_SEARCH_STEPS) return;

        const fillRate = currentH / stockH;
        
        // Update best solution if this path is better
        if (fillRate > bestFillRate) {
            bestFillRate = fillRate;
            bestSolution = [...currentStrips];
        }

        if (bestFillRate > 0.9995) return; // Perfect fit found

        for (const h of uniqueHeights) {
            const gap = currentStrips.length > 0 ? kerf : 0;
            // Precise floating point check
            if (currentH + gap + h <= stockH + 0.1) {
                const usedW = usedDemand.get(h) || 0;
                const availableW = demandMap.get(h) || 0;
                
                // Heuristic: Ensure we don't plan more strips than we have parts for
                if (usedW < availableW) {
                     const nextUsed = new Map(usedDemand);
                     nextUsed.set(h, usedW + stockW); 
                     search(currentH + gap + h, [...currentStrips, h], nextUsed);
                     if (bestFillRate > 0.9995) return; 
                }
            }
        }
    }

    search(0, [], new Map());
    return bestSolution;
}

// --- Algorithm 1: Knapsack Guided Strip Packer ---
class KnapsackStripPacker {
  binWidth: number;
  binHeight: number;
  kerf: number;
  log: string[] = [];

  constructor(width: number, height: number, kerf: number) {
    this.binWidth = width;
    this.binHeight = height;
    this.kerf = kerf;
  }

  pack(parts: Part[], predefinedStrips: number[]): { placed: PlacedPart[], remaining: Part[], log: string[] } {
      const placedParts: PlacedPart[] = [];
      let remaining = [...parts];
      let currentY = 0;

      for (const stripH of predefinedStrips) {
          if (currentY + stripH > this.binHeight) break;

          const candidates: { w: number, part: Part, rotated: boolean, originalIdx: number }[] = [];
          
          remaining.forEach((p, idx) => {
              const epsilon = 1.0;
              const fitsNormal = Math.abs(p.h - stripH) < epsilon;
              const fitsRotated = p.allowRotate && Math.abs(p.w - stripH) < epsilon;

              if (fitsNormal) candidates.push({ w: p.w, part: p, rotated: false, originalIdx: idx });
              else if (fitsRotated) candidates.push({ w: p.h, part: p, rotated: true, originalIdx: idx });
          });

          if (candidates.length === 0) continue;

          const sol = solveLineBestFit(candidates, this.binWidth, this.kerf);
          
          let currentX = 0;
          const stripPartsToRemove = new Set<string>();

          for (const idx of sol.indices) {
              const c = candidates.find(x => x.originalIdx === idx);
              if (!c || stripPartsToRemove.has(c.part.id)) continue;

              placedParts.push({
                  x: currentX,
                  y: currentY,
                  w: c.w,
                  h: stripH, 
                  label: c.part.label,
                  rotated: c.rotated,
                  originalId: c.part.id
              });
              currentX += c.w + this.kerf;
              stripPartsToRemove.add(c.part.id);
          }

          remaining = remaining.filter(p => !stripPartsToRemove.has(p.id));
          currentY += stripH + this.kerf;
      }

      return { placed: placedParts, remaining, log: this.log };
  }
}

// --- Algorithm 2: MaxRects Packer (The Gold Standard for 2D Packing) ---
type MaxRectsHeuristic = 'BSSF' | 'BLSF' | 'BAF' | 'ContactPoint'; 

class MaxRectsPacker {
    binWidth: number;
    binHeight: number;
    kerf: number;
    freeRects: FreeRect[];
    log: string[] = [];
    placedPartsRef: PlacedPart[] = []; 

    constructor(width: number, height: number, kerf: number) {
        this.binWidth = width;
        this.binHeight = height;
        this.kerf = kerf;
        this.freeRects = [{x: 0, y: 0, w: width, h: height}];
    }

    pack(parts: Part[], method: MaxRectsHeuristic = 'BSSF'): { placed: PlacedPart[], remaining: Part[], log: string[] } {
        const placed: PlacedPart[] = [];
        let remaining = [...parts]; 
        this.placedPartsRef = [];

        let placedSomething = true;
        while (placedSomething && remaining.length > 0) {
            placedSomething = false;
            
            let bestScore = method === 'ContactPoint' ? -1 : Number.MAX_VALUE;
            let bestRectIdx = -1;
            let bestPartIdx = -1;
            let bestRotated = false;

            // Limit search window for performance on large datasets
            const searchWindow = remaining.length > 400 ? 400 : remaining.length;

            for (let i = 0; i < searchWindow; i++) {
                const p = remaining[i];
                for (let j = 0; j < this.freeRects.length; j++) {
                    const f = this.freeRects[j];
                    if (f.w <= 0 || f.h <= 0) continue;

                    // Check Normal
                    if (p.w <= f.w && p.h <= f.h) {
                        const score = this.score(method, f, p.w, p.h);
                        const isBetter = method === 'ContactPoint' ? score > bestScore : score < bestScore;
                        if (isBetter) {
                            bestScore = score; bestRectIdx = j; bestPartIdx = i; bestRotated = false;
                        }
                    }
                    // Check Rotated
                    if (p.allowRotate && p.h <= f.w && p.w <= f.h) {
                         const score = this.score(method, f, p.h, p.w);
                         const isBetter = method === 'ContactPoint' ? score > bestScore : score < bestScore;
                         if (isBetter) {
                            bestScore = score; bestRectIdx = j; bestPartIdx = i; bestRotated = true;
                        }
                    }
                }
            }

            if (bestPartIdx !== -1) {
                const p = remaining[bestPartIdx];
                const f = this.freeRects[bestRectIdx];
                const isRot = bestRotated;
                const w = isRot ? p.h : p.w;
                const h = isRot ? p.w : p.h;

                const newPlacedPart = {
                    x: f.x, y: f.y, w, h, label: p.label, rotated: isRot, originalId: p.id
                };
                placed.push(newPlacedPart);
                this.placedPartsRef.push(newPlacedPart);

                // Update Free Rectangles
                this.placeRect(newPlacedPart);
                
                remaining.splice(bestPartIdx, 1);
                placedSomething = true;
            }
        }
        return { placed, remaining, log: this.log };
    }

    score(method: MaxRectsHeuristic, f: FreeRect, w: number, h: number): number {
        const areaFit = f.w * f.h - w * h;
        const leftOverW = Math.abs(f.w - w);
        const leftOverH = Math.abs(f.h - h);

        switch(method) {
            case 'BSSF': 
                return Math.min(leftOverW, leftOverH);
            case 'BLSF': 
                return Math.max(leftOverW, leftOverH);
            case 'BAF': 
                return areaFit;
            case 'ContactPoint': 
                return this.calculateContactScore(f.x, f.y, w, h);
            default:
                return Math.min(leftOverW, leftOverH);
        }
    }

    calculateContactScore(x: number, y: number, w: number, h: number): number {
        let score = 0;
        // Check bin edges
        if (x === 0 || x + w === this.binWidth) score += h;
        if (y === 0 || y + h === this.binHeight) score += w;
        
        // Check other parts
        for (const p of this.placedPartsRef) {
            if (p.x === x + w || p.x + p.w === x) {
                // Vertical contact
                if (p.y < y + h && p.y + p.h > y) {
                    score += Math.min(p.y + p.h, y + h) - Math.max(p.y, y);
                }
            }
            if (p.y === y + h || p.y + p.h === y) {
                // Horizontal contact
                if (p.x < x + w && p.x + p.w > x) {
                     score += Math.min(p.x + p.w, x + w) - Math.max(p.x, x);
                }
            }
        }
        return score;
    }

    placeRect(placedRect: {x: number, y: number, w: number, h: number}) {
        const newFreeRects: FreeRect[] = [];
        for(const f of this.freeRects) {
            if (this.isIntersecting(f, placedRect)) {
                // Split
                // Top
                if (placedRect.y > f.y && placedRect.y < f.y + f.h) {
                    newFreeRects.push({ x: f.x, y: f.y, w: f.w, h: placedRect.y - f.y });
                }
                // Bottom
                if (placedRect.y + placedRect.h < f.y + f.h) {
                    newFreeRects.push({ 
                        x: f.x, 
                        y: placedRect.y + placedRect.h + this.kerf, 
                        w: f.w, 
                        h: (f.y + f.h) - (placedRect.y + placedRect.h + this.kerf) 
                    });
                }
                // Left
                if (placedRect.x > f.x && placedRect.x < f.x + f.w) {
                    newFreeRects.push({ x: f.x, y: f.y, w: placedRect.x - f.x, h: f.h });
                }
                // Right
                if (placedRect.x + placedRect.w < f.x + f.w) {
                    newFreeRects.push({ 
                        x: placedRect.x + placedRect.w + this.kerf, 
                        y: f.y, 
                        w: (f.x + f.w) - (placedRect.x + placedRect.w + this.kerf), 
                        h: f.h 
                    });
                }
            } else {
                newFreeRects.push(f);
            }
        }
        this.freeRects = newFreeRects;
        this.pruneFreeList();
    }

    isIntersecting(f: FreeRect, p: {x: number, y: number, w: number, h: number}): boolean {
        return p.x < f.x + f.w && p.x + p.w > f.x && p.y < f.y + f.h && p.y + p.h > f.y;
    }

    pruneFreeList() {
        this.freeRects = this.freeRects.filter(f => f.w > 0 && f.h > 0);
        for (let i = 0; i < this.freeRects.length; i++) {
            for (let j = 0; j < this.freeRects.length; j++) {
                if (i === j) continue;
                if (this.isContained(this.freeRects[i], this.freeRects[j])) {
                    this.freeRects.splice(i, 1);
                    i--;
                    break;
                }
            }
        }
    }

    isContained(a: FreeRect, b: FreeRect): boolean {
        return a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h;
    }
}

// --- Main Application ---

const App = () => {
  const [activeTab, setActiveTab] = useState<'input' | 'results'>('input');
  const [showInfo, setShowInfo] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [progress, setProgress] = useState(0);
  
  // Data State
  const [stock, setStock] = useState<Stock[]>([
    { id: 's1', w: 3660, h: 1830, qty: 100, label: 'Стандартна Плоча', material: 'Generic' }
  ]);
  const [parts, setParts] = useState<Part[]>([]);
  const [config, setConfig] = useState({
    kerf: 4.8, 
    trim: 10, 
  });

  const [productMultipliers, setProductMultipliers] = useState<Record<string, number>>({});
  const [selectedMaterial, setSelectedMaterial] = useState<string>('All');

  // Results State
  const [finalResult, setFinalResult] = useState<OptimizationResult | null>(null);
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [isAiLoading, setIsAiLoading] = useState(false);
  const [aiPrompt, setAiPrompt] = useState("");
  const [showAiModal, setShowAiModal] = useState(false);

  const availableMaterials = useMemo(() => {
    const mats = new Set(parts.map(p => p.material || 'Неизвестен'));
    return ['All', ...Array.from(mats).sort()];
  }, [parts]);

  const filteredParts = useMemo(() => {
    if (selectedMaterial === 'All') return parts;
    return parts.filter(p => (p.material || 'Неизвестен') === selectedMaterial);
  }, [parts, selectedMaterial]);

  const uniqueProducts = useMemo(() => {
    const prods = new Set(parts.map(p => p.product));
    return Array.from(prods).sort();
  }, [parts]);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
      const buffer = e.target?.result as ArrayBuffer;
      const decoderUtf8 = new TextDecoder('utf-8');
      const textUtf8 = decoderUtf8.decode(buffer);
      
      const markers = ['Материал', 'Фладер', 'Детайл', 'Material'];
      const hasMarkers = markers.some(m => textUtf8.includes(m));

      if (hasMarkers) {
        parseCSV(textUtf8);
      } else {
        try {
          const decoderWin = new TextDecoder('windows-1251');
          const textWin = decoderWin.decode(buffer);
          parseCSV(textWin);
        } catch (err) {
            console.warn("Windows-1251 decoding failed, falling back to UTF-8", err);
            parseCSV(textUtf8);
        }
      }
    };
    reader.readAsArrayBuffer(file);
    event.target.value = '';
  };

  const parseCSV = (text: string): boolean => {
    const lines = text.split(/\r?\n/);
    let headerIndex = -1;
    let separator = ';';

    for(let i=0; i<Math.min(lines.length, 30); i++) {
        const line = lines[i];
        const colsSemi = line.split(';').map(c => c.trim());
        if(colsSemi.includes('L') && colsSemi.includes('B')) {
            headerIndex = i;
            separator = ';';
            break;
        }
        const colsComma = line.split(',').map(c => c.trim());
        if(colsComma.includes('L') && colsComma.includes('B')) {
            headerIndex = i;
            separator = ',';
            break;
        }
    }

    if(headerIndex === -1) {
        alert("Не мога да открия заглавния ред. Уверете се, че файлът съдържа колони 'L' и 'B'.");
        return false;
    }

    const headers = lines[headerIndex].split(separator).map(h => h.trim().replace(/^"|"$/g, ''));
    
    const getIdx = (patterns: string[]) => {
        return headers.findIndex(h => patterns.some(p => h.toLowerCase() === p.toLowerCase()));
    };
    const getExactIdx = (patterns: string[]) => {
         return headers.findIndex(h => patterns.some(p => h === p));
    };

    const idxL = getExactIdx(['L', 'Length', 'Дължина']);
    const idxB = getExactIdx(['B', 'Width', 'Ширина']);
    const idxQ = getIdx(['Q', 'Qty', 'Quantity', 'Брой', 'Pcs']);
    let idxLabel = getIdx(['Детайл', 'Detail', 'Label', 'Description', 'Part', 'Описание']);
    if (idxLabel === -1) idxLabel = headers.length > 5 ? 5 : 0;

    const idxMat = getIdx(['Материал', 'Material', 'Substrate']);
    const idxGrain = getIdx(['Фладер', 'Grain', 'Texture', 'Grain Direction']);
    const idxArticle = getIdx(['Артикул', 'Article', 'Product', 'Item']);

    if (idxL === -1 || idxB === -1) return false;

    const newParts: Part[] = [];
    const newMultipliers = { ...productMultipliers };

    for(let i = headerIndex + 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if(!line) continue;
        const cols = line.split(separator).map(c => c.trim().replace(/^"|"$/g, ''));
        
        if(cols.length < Math.max(idxL, idxB) + 1) continue;

        let l = parseFloat(cols[idxL].replace(',', '.'));
        let b = parseFloat(cols[idxB].replace(',', '.'));
        let q = idxQ !== -1 ? parseFloat(cols[idxQ].replace(',', '.')) : 1;
        if(isNaN(l) || isNaN(b) || isNaN(q)) continue;

        const label = idxLabel !== -1 && cols[idxLabel] ? cols[idxLabel] : `Детайл ${i}`;
        const material = idxMat !== -1 && cols[idxMat] ? cols[idxMat] : 'Generic';
        const product = idxArticle !== -1 && cols[idxArticle] ? cols[idxArticle] : 'По поръчка';
        
        let allowRotate = true;
        if (idxGrain !== -1) {
            const gVal = cols[idxGrain]?.trim();
            if (gVal === '1' || gVal.toLowerCase() === 'true' || gVal.toLowerCase() === 'yes' || gVal === 'Да') {
                allowRotate = false;
            }
        }

        if (newMultipliers[product] === undefined) newMultipliers[product] = 50;

        newParts.push({
            id: `csv-${Date.now()}-${i}`,
            label, w: l, h: b, baseQty: q,
            qty: q * (newMultipliers[product] || 50),
            material, product, allowRotate
        });
    }

    if (newParts.length === 0) {
        alert("Няма валидни детайли във файла.");
        return false;
    }

    setProductMultipliers(newMultipliers);
    setParts(prev => [...prev, ...newParts]);
    return true;
  };

  const handleProductMultiplierChange = (productName: string, newMultiplier: number) => {
    const updatedMultipliers = { ...productMultipliers, [productName]: newMultiplier };
    setProductMultipliers(updatedMultipliers);
    const updatedParts = parts.map(part => {
        if (part.product === productName) return { ...part, qty: part.baseQty * newMultiplier };
        return part;
    });
    setParts(updatedParts);
  };

  const handleSaveReport = () => {
      if (!finalResult) return;
      
      let text = `Strategy: ${finalResult.strategyName}\n`;
      text += `Total Waste: ${finalResult.totalWaste.toFixed(2)}%\n\n`;
      
      finalResult.sheets.forEach((sheet, i) => {
          text += `SHEET ${i+1} (${sheet.w}x${sheet.h}) [${sheet.strategyUsed || 'Mixed'}]:\n`;
          text += `Efficiency: ${sheet.efficiency.toFixed(2)}%\n`;
          sheet.parts.forEach(p => {
              text += ` - Part "${p.label}" [${Math.round(p.w)}x${Math.round(p.h)}] at X:${Math.round(p.x)}, Y:${Math.round(p.y)}${p.rotated ? ' (R)' : ''}\n`;
          });
          text += '\n';
      });

      const blob = new Blob([text], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `optimization-report-${new Date().toISOString().slice(0,10)}.txt`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
  };

  const handleSaveDebugLog = () => {
    if (!finalResult || !finalResult.debugLog) return;
    const blob = new Blob([finalResult.debugLog], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `debug-log-${new Date().toISOString().slice(0,10)}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  // --- MONTE CARLO OPTIMIZATION ---
  const runOptimization = async () => {
    try {
        setIsOptimizing(true);
        setStatusMessage("Initializing Global Optimization...");
        setProgress(0);
        await new Promise(resolve => setTimeout(resolve, 50));

        let flatParts: Part[] = [];
        filteredParts.forEach(p => {
            for(let i=0; i<p.qty; i++) {
                flatParts.push({ ...p, id: `${p.id}_${i}` });
            }
        });

        if (flatParts.length === 0) {
            setIsOptimizing(false);
            return;
        }

        const ITERATIONS = 120; 
        let bestResult: OptimizationResult | null = null;
        let bestWaste = 100;

        for (let i = 0; i < ITERATIONS; i++) {
            if (i % 5 === 0) {
                const pct = Math.round((i / ITERATIONS) * 100);
                setProgress(pct);
                setStatusMessage(`Simulating Scenario ${i}/${ITERATIONS} (Best: ${bestWaste.toFixed(2)}%)...`);
                await new Promise(resolve => setTimeout(resolve, 0));
            }

            // Shuffle with bias for the main part sorting
            const sortMode = Math.random();
            let sortDesc = "";
            let currentParts = [...flatParts];
            
            if (sortMode < 0.20) {
                // Area Descending
                currentParts.sort((a,b) => (b.w * b.h) - (a.w * a.h));
                sortDesc = "Area Desc";
            } else if (sortMode < 0.40) {
                // Perimeter Descending
                currentParts.sort((a,b) => (b.w + b.h) - (a.w + a.h));
                sortDesc = "Perimeter Desc";
            } else if (sortMode < 0.60) {
                // Max Dimension Descending
                currentParts.sort((a,b) => Math.max(b.w,b.h) - Math.max(a.w,a.h));
                sortDesc = "Long Side Desc";
            } else if (sortMode < 0.70) {
                // Ratio Descending (Squarest First)
                 currentParts.sort((a,b) => Math.min(b.w,b.h)/Math.max(b.w,b.h) - Math.min(a.w,a.h)/Math.max(a.w,a.h));
                 sortDesc = "Ratio Desc";
            } else {
                // Random Shuffle
                currentParts.sort(() => Math.random() - 0.5);
                sortDesc = "Random";
            }
            
            // Explicitly cycle through Knapsack Sort Modes to find the "magic lock"
            // Phases:
            // 0-30: Descending (Standard Greedy)
            // 30-60: Ascending (Small First - Helps finding 488+488+806)
            // 60-90: Random (Pure Luck)
            // 90+: MaxRects Only
            
            let knapsackSortMode: 'desc' | 'asc' | 'random' = 'desc';
            let disableKnapsack = false;
            
            if (i >= 30 && i < 60) knapsackSortMode = 'asc';
            if (i >= 60 && i < 90) knapsackSortMode = 'random';
            if (i >= 90) disableKnapsack = true;

            const res = runMultiStrategySimulation(currentParts, stock, config, sortDesc, knapsackSortMode, disableKnapsack);

            if (res.totalWaste < bestWaste) {
                bestWaste = res.totalWaste;
                bestResult = res;
                if (bestWaste < 3.5) break; // Aggressive exit if perfect
            }
        }

        if (bestResult) {
            setFinalResult(bestResult);
            setActiveTab('results');
        }

    } catch (error) {
        console.error("Optimization failed:", error);
        alert("Възникна грешка по време на оптимизацията.");
    } finally {
        setIsOptimizing(false);
        setStatusMessage("");
        setProgress(0);
    }
  };

  // --- Core: Multi-Strategy Per Sheet ---
  const runMultiStrategySimulation = (
      inputParts: Part[], 
      stockTemplates: Stock[], 
      config: any,
      sortStrategyDescription: string,
      knapsackSortMode: 'desc' | 'asc' | 'random',
      disableKnapsack: boolean
    ): OptimizationResult => {
      
      const debugLog: string[] = [];
      debugLog.push(`=== SIMULATION START ===`);
      debugLog.push(`Sort: ${sortStrategyDescription}, KS Mode: ${knapsackSortMode}, NoKS: ${disableKnapsack}`);

      const resultSheets: SheetResult[] = [];
      let pendingParts = [...inputParts];
      let stockIndex = 0;
      
      while (pendingParts.length > 0) {
          let currentStockTemplate: Stock;
          if (stockIndex < stockTemplates.length) {
              currentStockTemplate = stockTemplates[stockIndex];
          } else {
              currentStockTemplate = stockTemplates.length > 0 
                  ? stockTemplates[stockTemplates.length - 1] 
                  : { id: 'def', w: 2800, h: 2070, qty: 1, label: 'Default', material: 'Generic' } as Stock;
          }

          const stockW = currentStockTemplate.w;
          const stockH = currentStockTemplate.h;
          const workableW = stockW - (config.trim * 2);
          const workableH = stockH - (config.trim * 2);

          const candidates: { 
              placed: PlacedPart[], 
              remaining: Part[], 
              efficiency: number, 
              usedArea: number,
              strategy: string,
              cutDir: 'Horizontal' | 'Vertical' | 'Mixed',
              notes: string,
              mathLogs: string[]
          }[] = [];

          // --- Strategy Set 1: Knapsack Strips ---
          if (!disableKnapsack) {
             const optimalStrips = solveVerticalKnapsack(workableH, workableW, pendingParts, config.kerf, knapsackSortMode);
             if (optimalStrips.length > 0) {
                 const packer = new KnapsackStripPacker(workableW, workableH, config.kerf);
                 const { placed, remaining, log } = packer.pack(pendingParts, optimalStrips);
                 const usedArea = placed.reduce((sum, p) => sum + (p.w * p.h), 0);
                 candidates.push({ 
                     placed, remaining, usedArea, 
                     efficiency: usedArea, strategy: `Knapsack Strip (H) - ${knapsackSortMode}`, cutDir: 'Horizontal',
                     notes: `Strips: ${optimalStrips.join(', ')}`,
                     mathLogs: log
                 });
             }
          }
          
          if (!disableKnapsack) {
             const optimalStrips = solveVerticalKnapsack(workableW, workableH, pendingParts, config.kerf, knapsackSortMode);
             if (optimalStrips.length > 0) {
                 const packer = new KnapsackStripPacker(workableH, workableW, config.kerf);
                 const { placed, remaining, log } = packer.pack(pendingParts, optimalStrips);
                 const allPlaced = placed.map(p => ({
                     ...p, x: p.y, y: p.x, w: p.h, h: p.w, rotated: !p.rotated
                 }));
                 const usedArea = allPlaced.reduce((sum, p) => sum + (p.w * p.h), 0);
                 candidates.push({ 
                     placed: allPlaced, remaining, usedArea, 
                     efficiency: usedArea, strategy: `Knapsack Strip (V) - ${knapsackSortMode}`, cutDir: 'Vertical',
                     notes: `Strips: ${optimalStrips.join(', ')}`,
                     mathLogs: log
                 });
             }
          }

          // --- Strategy Set 2: MaxRects Bin Packing ---
          const heuristics: MaxRectsHeuristic[] = ['BSSF', 'ContactPoint', 'BAF']; 

          for (const h of heuristics) {
             const packer = new MaxRectsPacker(workableW, workableH, config.kerf);
             const { placed, remaining, log } = packer.pack(pendingParts, h); 
             const usedArea = placed.reduce((sum, p) => sum + (p.w * p.h), 0);
             candidates.push({ 
                 placed, remaining, usedArea, 
                 efficiency: usedArea, 
                 strategy: `MaxRects (${h})`, 
                 cutDir: 'Mixed', 
                 notes: 'Optimal Nesting', 
                 mathLogs: log 
             });
          }

          // --- Pick The Winner ---
          candidates.sort((a, b) => b.efficiency - a.efficiency);
          const best = candidates[0];

          if (!best || (best.placed.length === 0 && pendingParts.length > 0)) {
              console.warn("Could not fit any part in empty sheet. Skipping part.");
              pendingParts.shift(); 
              continue;
          }

          debugLog.push(`\nSHEET ${stockIndex + 1} WINNER: ${best.strategy} (Eff: ${((best.efficiency / (stockW * stockH)) * 100).toFixed(2)}%)`);
          if (best.notes) debugLog.push(`Details: ${best.notes}`);
          
          pendingParts = best.remaining;

          const offsetParts = best.placed.map(p => ({
              ...p,
              x: p.x + config.trim,
              y: p.y + config.trim
          }));

          const totalArea = stockW * stockH;
          
          resultSheets.push({
              stockId: `${currentStockTemplate.id}-${stockIndex}`,
              w: stockW,
              h: stockH,
              parts: offsetParts,
              waste: totalArea - best.usedArea,
              efficiency: (best.usedArea / totalArea) * 100,
              material: currentStockTemplate.material || 'Mixed',
              cutDirection: best.cutDir,
              strategyUsed: best.strategy
          });

          stockIndex++;
      }

      const totalSheetArea = resultSheets.reduce((acc, s) => acc + (s.w * s.h), 0);
      const placedPartArea = resultSheets.reduce((acc, s) => acc + s.parts.reduce((pa, p) => pa + (p.w * p.h), 0), 0);
      const totalWaste = totalSheetArea > 0 ? ((totalSheetArea - placedPartArea) / totalSheetArea) * 100 : 0;

      return {
          sheets: resultSheets,
          totalParts: inputParts.length,
          placedPartsCount: inputParts.length - pendingParts.length,
          missingParts: pendingParts.length,
          totalWaste,
          avgEfficiency: 100 - totalWaste,
          strategyName: `Adaptive Hybrid (Sort: ${sortStrategyDescription})`,
          debugLog: debugLog.join('\n')
      };
  };

  const handleAiParse = async () => {
    if (!aiPrompt.trim()) return;
    setIsAiLoading(true);
    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const response = await ai.models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: `Parse this woodworking project description (in Bulgarian or English) into a cut list. Input: "${aiPrompt}". Return JSON array with properties: length (number), width (number), quantity (number), label (string), material (string, optional).`,
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                length: { type: Type.NUMBER },
                width: { type: Type.NUMBER },
                quantity: { type: Type.NUMBER },
                label: { type: Type.STRING },
                material: { type: Type.STRING }
              },
              required: ["length", "width", "quantity"]
            }
          }
        }
      });
      const text = response.text;
      if (text) {
        const parsed = JSON.parse(text);
        const newParts: Part[] = parsed.map((p: any, idx: number) => ({
          id: `ai-${Date.now()}-${idx}`,
          w: p.length || 0,
          h: p.width || 0,
          baseQty: p.quantity || 1,
          qty: p.quantity || 1,
          label: p.label || 'Детайл',
          material: p.material || 'Generic',
          product: 'AI Импорт',
          allowRotate: true
        }));
        if(productMultipliers['AI Импорт'] === undefined) setProductMultipliers(prev => ({...prev, 'AI Импорт': 1}));
        setParts([...parts, ...newParts]);
        setShowAiModal(false);
        setAiPrompt("");
      }
    } catch (e) {
      console.error("AI Error", e);
      alert("AI Анализът е неуспешен.");
    } finally {
      setIsAiLoading(false);
    }
  };

  const updatePart = (id: string, field: keyof Part, value: any) => {
    setParts(parts.map(p => {
        if(p.id !== id) return p;
        const updated = { ...p, [field]: value };
        if(field === 'baseQty') updated.qty = (value as number) * (productMultipliers[p.product] || 1);
        return updated;
    }));
  };
  const removePart = (id: string) => setParts(parts.filter(p => p.id !== id));
  const clearAllParts = () => {
      if(confirm('Сигурни ли сте, че искате да изтриете всички детайли?')) {
          setParts([]);
          setProductMultipliers({});
          setFinalResult(null);
      }
  };

  return (
    <div className="h-screen flex flex-col font-sans text-slate-900 bg-slate-50 overflow-hidden">
      <header className="bg-slate-900 text-white h-14 flex items-center justify-between px-6 shrink-0 z-20 shadow-lg">
        <div className="flex items-center gap-2">
          <Scissors className="text-orange-500 w-6 h-6" />
          <h1 className="text-lg font-bold tracking-tight">СмартЛист <span className="text-orange-500">Pro v2.0</span></h1>
          <div className="relative ml-1">
             <button 
                onClick={() => setShowInfo(!showInfo)}
                className="w-4 h-4 rounded-full border border-slate-600 text-slate-400 hover:text-white hover:border-slate-300 flex items-center justify-center text-[10px] transition-colors"
             >
                ?
             </button>
             {showInfo && (
                <div className="absolute left-6 top-1/2 -translate-y-1/2 w-max bg-slate-800 text-white text-xs px-3 py-1.5 rounded-md shadow-lg border border-slate-700 animate-in fade-in slide-in-from-left-2 duration-200 z-50">
                    <div className="font-medium">разработил Христо Елков</div>
                    <div className="absolute top-1/2 -left-1 -translate-y-1/2 border-4 border-transparent border-r-slate-800"></div>
                </div>
             )}
          </div>
        </div>
        
        <div className="flex items-center gap-3">
            <div className="hidden md:flex items-center gap-4 text-xs text-slate-400 mr-4 border-r border-slate-700 pr-4">
                <span>Детайли: <strong className="text-white">{parts.length}</strong></span>
                <span>Материали: <strong className="text-white">{availableMaterials.length - 1}</strong></span>
                <span>Продукти: <strong className="text-white">{uniqueProducts.length}</strong></span>
            </div>
            
            <button 
                onClick={runOptimization}
                disabled={isOptimizing || filteredParts.length === 0}
                className="flex items-center gap-2 bg-orange-600 hover:bg-orange-700 disabled:bg-slate-700 disabled:text-slate-500 px-4 py-1.5 rounded text-sm font-bold shadow-md transition-all active:scale-95 relative overflow-hidden"
            >
                {isOptimizing ? (
                    <>
                        <div className="absolute inset-0 bg-black/10">
                            <div className="h-full bg-orange-500 transition-all duration-300" style={{ width: `${progress}%` }}></div>
                        </div>
                        <div className="relative flex items-center gap-2 z-10">
                            <RefreshCw className="w-4 h-4 animate-spin" />
                            <span className="tabular-nums">{progress}%</span>
                        </div>
                    </>
                ) : (
                    <>
                        Оптимизирай
                        <Calculator className="w-4 h-4" />
                    </>
                )}
            </button>
        </div>
      </header>

      <div className="flex-1 flex overflow-hidden">
        
        <aside className="w-80 bg-white border-r border-slate-200 flex flex-col shadow-sm z-10 shrink-0">
             <div className="grid grid-cols-2 border-b border-slate-200">
                <button 
                    onClick={() => setActiveTab('input')}
                    className={`py-3 text-xs font-bold uppercase tracking-wide ${activeTab === 'input' ? 'text-orange-600 border-b-2 border-orange-600 bg-orange-50' : 'text-slate-500 hover:bg-slate-50'}`}
                >
                    Въвеждане
                </button>
                <button 
                    onClick={() => setActiveTab('results')}
                    className={`py-3 text-xs font-bold uppercase tracking-wide ${activeTab === 'results' ? 'text-orange-600 border-b-2 border-orange-600 bg-orange-50' : 'text-slate-500 hover:bg-slate-50'}`}
                >
                    Резултати
                </button>
             </div>

             <div className="flex-1 overflow-y-auto p-4 space-y-6">
                <div className="space-y-3">
                    <h3 className="text-xs font-bold text-slate-800 uppercase flex items-center gap-2">
                        <Settings className="w-3.5 h-3.5" /> Настройки на машината
                    </h3>
                    <div className="grid grid-cols-2 gap-3">
                        <div className="bg-slate-50 p-2 rounded border border-slate-200">
                            <label className="text-[10px] text-slate-500 uppercase font-bold block mb-1">Нож (мм)</label>
                            <input 
                                type="number" value={config.kerf} 
                                onChange={e => setConfig({...config, kerf: parseFloat(e.target.value)})}
                                className="w-full bg-white border border-slate-300 rounded px-2 py-1 text-sm font-medium" 
                            />
                        </div>
                        <div className="bg-slate-50 p-2 rounded border border-slate-200">
                            <label className="text-[10px] text-slate-500 uppercase font-bold block mb-1">Окрайчване (мм)</label>
                            <input 
                                type="number" value={config.trim} 
                                onChange={e => setConfig({...config, trim: parseFloat(e.target.value)})}
                                className="w-full bg-white border border-slate-300 rounded px-2 py-1 text-sm font-medium" 
                            />
                        </div>
                    </div>
                </div>

                <div className="space-y-3">
                    <h3 className="text-xs font-bold text-slate-800 uppercase flex items-center gap-2">
                        <Box className="w-3.5 h-3.5" /> Наличност в склада
                    </h3>
                    <div className="space-y-2">
                        {stock.map((s, idx) => (
                            <div key={s.id} className="bg-slate-50 border border-slate-200 rounded p-3 text-sm">
                                <div className="flex justify-between mb-2">
                                    <input 
                                        value={s.label}
                                        onChange={e => {
                                            const newStock = [...stock];
                                            newStock[idx].label = e.target.value;
                                            setStock(newStock);
                                        }}
                                        className="font-bold bg-white border border-slate-200 rounded px-2 focus:border-orange-300 outline-none w-2/3"
                                    />
                                    <span className="text-xs bg-slate-200 px-1.5 py-0.5 rounded text-slate-600 opacity-50">Безкрайна</span>
                                </div>
                                <div className="flex gap-2 mb-2">
                                    <div className="flex-1">
                                        <label className="text-[10px] text-slate-400 block">Ш (мм)</label>
                                        <input type="number" value={s.w} className="w-full border rounded px-1 py-0.5 bg-white text-slate-900" 
                                            onChange={e => { const ns = [...stock]; ns[idx].w = parseFloat(e.target.value); setStock(ns); }}
                                        />
                                    </div>
                                    <div className="flex-1">
                                        <label className="text-[10px] text-slate-400 block">В (мм)</label>
                                        <input type="number" value={s.h} className="w-full border rounded px-1 py-0.5 bg-white text-slate-900" 
                                            onChange={e => { const ns = [...stock]; ns[idx].h = parseFloat(e.target.value); setStock(ns); }}
                                        />
                                    </div>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>

                {uniqueProducts.length > 0 && (
                    <div className="space-y-3">
                        <h3 className="text-xs font-bold text-slate-800 uppercase flex items-center gap-2">
                            <Package className="w-3.5 h-3.5" /> Продукти (Сглобки)
                        </h3>
                        <div className="space-y-2 max-h-48 overflow-y-auto">
                            {uniqueProducts.map((prod) => (
                                <div key={prod} className="bg-indigo-50 border border-indigo-100 rounded p-2 text-sm flex items-center justify-between">
                                    <div className="w-2/3">
                                        <div className="font-bold text-indigo-900 truncate" title={prod}>{prod}</div>
                                        <div className="text-[10px] text-indigo-400">{parts.filter(p => p.product === prod).length} детайла</div>
                                    </div>
                                    <div className="flex flex-col items-end">
                                        <label className="text-[9px] text-indigo-400 font-bold uppercase">Брой</label>
                                        <input 
                                            type="number" min="0" value={productMultipliers[prod] || 1} 
                                            onChange={e => handleProductMultiplierChange(prod, parseFloat(e.target.value) || 0)}
                                            className="w-12 text-center border border-indigo-200 rounded text-sm font-bold text-indigo-700 bg-white focus:ring-2 focus:ring-indigo-300 outline-none" 
                                        />
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>
                )}
             </div>
        </aside>

        <main className="flex-1 bg-slate-100 overflow-hidden flex flex-col relative">
            
            {activeTab === 'input' && (
                <div className="flex flex-col h-full">
                    <div className="bg-white border-b border-slate-200 p-3 flex items-center justify-between gap-4 shrink-0 shadow-sm">
                        <div className="flex items-center gap-3">
                            <h2 className="text-sm font-bold text-slate-700 flex items-center gap-2">
                                <Layers className="w-4 h-4 text-slate-400" /> Списък с детайли
                            </h2>
                            <div className="h-4 w-px bg-slate-300"></div>
                            <div className="flex items-center gap-2">
                                <Filter className="w-3.5 h-3.5 text-slate-500" />
                                <select 
                                    value={selectedMaterial} onChange={(e) => setSelectedMaterial(e.target.value)}
                                    className="text-sm border border-slate-300 rounded px-2 py-1 bg-white focus:ring-2 focus:ring-orange-500 outline-none"
                                >
                                    {availableMaterials.map(m => <option key={m} value={m}>{m === 'All' ? 'Всички материали' : m}</option>)}
                                </select>
                            </div>
                        </div>
                        <div className="flex items-center gap-2">
                            <button onClick={clearAllParts} className="text-slate-400 hover:text-red-600 p-2 rounded hover:bg-red-50 transition-colors" title="Изчисти всичко">
                                <Trash2 className="w-4 h-4" />
                            </button>
                            <label className="cursor-pointer flex items-center gap-2 bg-slate-800 hover:bg-slate-700 text-white px-4 py-1.5 rounded text-xs font-bold transition-colors shadow-sm">
                                <Upload className="w-3.5 h-3.5" /> Импорт CSV
                                <input ref={fileInputRef} type="file" accept=".csv,.txt" className="hidden" onChange={handleFileUpload} />
                            </label>
                        </div>
                    </div>

                    <div className="flex-1 overflow-auto bg-slate-50 p-4">
                        {parts.length === 0 ? (
                             <div className="h-full flex flex-col items-center justify-center text-slate-400 border-2 border-dashed border-slate-300 rounded-lg">
                                <FileSpreadsheet className="w-16 h-16 mb-4 opacity-20" />
                                <p className="text-lg font-medium">Няма въведени детайли</p>
                                <p className="text-sm mt-1">Импортирайте CSV файл, за да започнете</p>
                            </div>
                        ) : (
                            <div className="bg-white border border-slate-300 shadow-sm rounded overflow-hidden min-w-[800px]">
                                <table className="w-full text-sm text-left">
                                    <thead className="bg-slate-100 text-slate-600 font-bold uppercase text-xs border-b border-slate-300">
                                        <tr>
                                            <th className="px-4 py-3 w-12 text-center">#</th>
                                            <th className="px-4 py-3">Име</th>
                                            <th className="px-4 py-3">Продукт</th>
                                            <th className="px-4 py-3">Материал</th>
                                            <th className="px-4 py-3 w-24 text-right">Дължина</th>
                                            <th className="px-4 py-3 w-24 text-right">Ширина</th>
                                            <th className="px-4 py-3 w-24 text-center">База</th>
                                            <th className="px-4 py-3 w-24 text-center">Общо</th>
                                            <th className="px-4 py-3 w-20 text-center">Фладер</th>
                                            <th className="px-4 py-3 w-12"></th>
                                        </tr>
                                    </thead>
                                    <tbody className="divide-y divide-slate-100">
                                        {filteredParts.map((part, idx) => (
                                            <tr key={part.id} className="hover:bg-blue-50 transition-colors group">
                                                <td className="px-4 py-2 text-center text-slate-400 text-xs">{idx + 1}</td>
                                                <td className="px-4 py-2 font-medium text-slate-800">
                                                    <input value={part.label} onChange={(e) => updatePart(part.id, 'label', e.target.value)} className="bg-white border border-transparent hover:border-slate-200 focus:border-orange-400 rounded px-2 py-0.5 w-full outline-none transition-all" />
                                                </td>
                                                <td className="px-4 py-2 text-xs text-indigo-600 font-medium">{part.product}</td>
                                                <td className="px-4 py-2 text-slate-600 text-xs">{part.material}</td>
                                                <td className="px-4 py-2 text-right">
                                                    <input type="number" value={part.w} onChange={(e) => updatePart(part.id, 'w', parseFloat(e.target.value))} className="bg-white border border-transparent hover:border-slate-200 focus:border-orange-400 rounded px-1 py-0.5 text-right w-20 outline-none transition-all" />
                                                </td>
                                                <td className="px-4 py-2 text-right">
                                                    <input type="number" value={part.h} onChange={(e) => updatePart(part.id, 'h', parseFloat(e.target.value))} className="bg-white border border-transparent hover:border-slate-200 focus:border-orange-400 rounded px-1 py-0.5 text-right w-20 outline-none transition-all" />
                                                </td>
                                                <td className="px-4 py-2 text-center">
                                                    <input type="number" value={part.baseQty} onChange={(e) => updatePart(part.id, 'baseQty', parseFloat(e.target.value))} className="bg-white border border-slate-200 focus:border-orange-400 rounded px-1 py-0.5 text-center w-12 outline-none text-slate-600 text-xs" />
                                                </td>
                                                <td className="px-4 py-2 text-center font-bold text-slate-800">{part.qty}</td>
                                                <td className="px-4 py-2 text-center">
                                                    <button onClick={() => updatePart(part.id, 'allowRotate', !part.allowRotate)} className={`p-1 rounded transition-colors ${!part.allowRotate ? 'text-red-500 bg-red-50' : 'text-slate-300 hover:text-green-500'}`}>
                                                        {!part.allowRotate ? <div className="text-[10px] font-bold px-1 border border-red-200">ДА</div> : <RotateCw className="w-4 h-4" />}
                                                    </button>
                                                </td>
                                                <td className="px-4 py-2 text-right">
                                                    <button onClick={() => removePart(part.id)} className="text-slate-300 hover:text-red-500 opacity-0 group-hover:opacity-100 transition-opacity">
                                                        <Trash2 className="w-4 h-4" />
                                                    </button>
                                                </td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                        )}
                    </div>
                    <div className="bg-white border-t border-slate-200 p-2 text-xs text-slate-500 flex justify-between px-4">
                        <span>Показани {filteredParts.length} детайла</span>
                        <span>Обща площ: {(filteredParts.reduce((acc, p) => acc + (p.w * p.h * p.qty), 0) / 1000000).toFixed(2)} m²</span>
                    </div>
                </div>
            )}

            {activeTab === 'results' && (
                <div className="h-full overflow-y-auto bg-slate-200 p-6">
                    {finalResult ? (
                        <div className="max-w-5xl mx-auto space-y-8 pb-24">
                            
                            {finalResult.missingParts > 0 && (
                                <div className="bg-red-50 border border-red-200 rounded-lg p-4 flex items-center gap-4 text-red-800 animate-pulse">
                                    <AlertTriangle className="w-8 h-8 text-red-600" />
                                    <div>
                                        <h4 className="font-bold">Оптимизацията е непълна</h4>
                                        <p className="text-sm">{finalResult.missingParts} детайла не можаха да бъдат разположени.</p>
                                    </div>
                                </div>
                            )}

                            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                                <div className="bg-white p-4 rounded-lg shadow-sm border-l-4 border-indigo-500">
                                    <h4 className="text-slate-400 text-xs font-bold uppercase">Материал</h4>
                                    <p className="text-lg font-bold text-slate-800 mt-1 truncate">{finalResult.sheets[0]?.material || 'Смесен'}</p>
                                </div>
                                <div className="bg-white p-4 rounded-lg shadow-sm border-l-4 border-orange-500">
                                    <h4 className="text-slate-400 text-xs font-bold uppercase">Брой Плочи</h4>
                                    <p className="text-3xl font-bold text-slate-800 mt-1">{finalResult.sheets.length}</p>
                                </div>
                                <div className="bg-white p-4 rounded-lg shadow-sm border-l-4 border-green-500">
                                    <h4 className="text-slate-400 text-xs font-bold uppercase">Фира (Waste)</h4>
                                    <p className={`text-3xl font-bold mt-1 ${finalResult.totalWaste < 12 ? 'text-green-600' : 'text-red-500'}`}>
                                        {finalResult.totalWaste.toFixed(2)}%
                                    </p>
                                </div>
                                <div className="bg-white p-4 rounded-lg shadow-sm border-l-4 border-blue-500">
                                    <h4 className="text-slate-400 text-xs font-bold uppercase">Стратегия</h4>
                                    <div className="flex items-center gap-2 mt-2">
                                        <Cpu className="w-4 h-4 text-blue-500" />
                                        <p className="text-xs font-bold text-slate-700 leading-tight truncate">{finalResult.strategyName}</p>
                                    </div>
                                </div>
                            </div>
                            
                            <div className="flex justify-end gap-2">
                                <button 
                                    onClick={handleSaveDebugLog}
                                    className="flex items-center gap-2 px-4 py-2 rounded shadow text-sm font-bold transition-all bg-slate-700 text-white hover:bg-slate-600 border border-slate-600"
                                >
                                    <FileText className="w-4 h-4" />
                                    Дебъг Лог
                                </button>
                                <button 
                                    onClick={handleSaveReport}
                                    className={`flex items-center gap-2 px-4 py-2 rounded shadow text-sm font-bold transition-all bg-white text-slate-600 hover:bg-slate-50 border border-slate-300`}
                                >
                                    <Download className="w-4 h-4" />
                                    Запази Доклад
                                </button>
                            </div>

                            {finalResult.sheets.map((sheet, idx) => (
                                <div key={idx} className="bg-white shadow-lg rounded-xl overflow-hidden ring-1 ring-slate-200">
                                    <div className="bg-slate-800 text-white px-5 py-3 flex justify-between items-center">
                                        <div className="flex items-center gap-3">
                                            <span className="bg-slate-700 text-slate-300 font-mono text-xs px-2 py-1 rounded">#{idx + 1}</span>
                                            <span className="font-bold text-sm">Разкрой</span>
                                            <span className="text-xs text-slate-400 font-mono">{sheet.w} x {sheet.h} mm</span>
                                        </div>
                                        <div className="flex gap-4 text-xs font-medium items-center">
                                            {sheet.cutDirection && (
                                                <span className="flex items-center gap-1 bg-slate-700 px-2 py-0.5 rounded text-indigo-300">
                                                    {sheet.cutDirection === 'Horizontal' ? <ArrowRight className="w-3 h-3" /> : sheet.cutDirection === 'Vertical' ? <ArrowDown className="w-3 h-3" /> : <div className="w-3 h-3 rounded-full border border-current" />}
                                                    {sheet.cutDirection === 'Horizontal' ? 'Лентов (H)' : sheet.cutDirection === 'Vertical' ? 'Лентов (V)' : 'Смесен'}
                                                </span>
                                            )}
                                            {sheet.strategyUsed && (
                                                <span className="hidden md:inline-block bg-slate-700 px-2 py-0.5 rounded text-xs text-slate-300">
                                                    {sheet.strategyUsed}
                                                </span>
                                            )}
                                            <span className="flex items-center gap-1">
                                                <div className="w-2 h-2 rounded-full bg-green-500"></div>
                                                Ефективност: {sheet.efficiency.toFixed(1)}%
                                            </span>
                                            <span className="flex items-center gap-1">
                                                <div className={`w-2 h-2 rounded-full ${sheet.waste / (sheet.w * sheet.h) > 0.15 ? 'bg-red-500' : 'bg-green-400'}`}></div>
                                                Фира: {(100 - sheet.efficiency).toFixed(1)}%
                                            </span>
                                        </div>
                                    </div>
                                    <div className="p-8 flex justify-center bg-slate-100 overflow-x-auto">
                                        <SheetVisualizer sheet={sheet} />
                                    </div>
                                </div>
                            ))}
                        </div>
                    ) : (
                        <div className="h-full flex flex-col items-center justify-center text-slate-400">
                             <AlertCircle className="w-16 h-16 mb-4 opacity-20" />
                             <p className="text-lg font-medium">Няма резултати</p>
                             <p className="text-sm">Заредете детайли и натиснете Оптимизирай</p>
                        </div>
                    )}
                </div>
            )}

        </main>
      </div>

      {showAiModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-50">
            <div className="bg-white rounded-xl shadow-2xl w-[600px] max-w-full p-6 animate-in fade-in zoom-in duration-200">
                <div className="flex justify-between items-center mb-6">
                    <h2 className="text-xl font-bold flex items-center gap-2 text-slate-800">
                        <Sparkles className="text-indigo-600 w-5 h-5" /> Умен Импорт (AI)
                    </h2>
                    <button onClick={() => setShowAiModal(false)} className="text-slate-400 hover:text-slate-600">
                        <Trash2 className="w-5 h-5" />
                    </button>
                </div>
                <p className="text-sm text-slate-600 mb-4 leading-relaxed">
                    Опишете проекта си (напр. "5 бели рафта 800x300") или поставете свободен текст. 
                    Gemini AI ще го превърне в структуриран списък за рязане.
                </p>
                <textarea 
                    value={aiPrompt}
                    onChange={(e) => setAiPrompt(e.target.value)}
                    className="w-full h-32 p-3 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 mb-6 text-sm resize-none"
                    placeholder="Пример: Трябва ми гардероб с 2 страници 2000x600, дъно и таван 800x600 и 3 рафта."
                />
                <div className="flex justify-end gap-3">
                    <button onClick={() => setShowAiModal(false)} className="px-4 py-2 text-slate-600 hover:bg-slate-100 rounded-lg text-sm font-medium">Отказ</button>
                    <button 
                        onClick={handleAiParse}
                        disabled={isAiLoading || !aiPrompt.trim()}
                        className="px-6 py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-sm font-bold flex items-center gap-2 disabled:opacity-50 shadow-md"
                    >
                        {isAiLoading ? 'Обработка...' : 'Импортирай'}
                        {!isAiLoading && <Sparkles className="w-4 h-4" />}
                    </button>
                </div>
            </div>
        </div>
      )}
    </div>
  );
};

const SheetVisualizer = ({ sheet }: { sheet: SheetResult }) => {
    const maxWidth = 800; 
    const scale = maxWidth / sheet.w;
    const height = sheet.h * scale;

    return (
        <div style={{ width: maxWidth, height: height, position: 'relative', background: 'white', border: '1px solid #94a3b8', boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.1)' }}>
            <div className="absolute inset-0 bg-red-50 pattern-diagonal-lines opacity-50" />
            
            {sheet.parts.map((part, i) => (
                <div
                    key={i}
                    style={{
                        position: 'absolute',
                        left: part.x * scale,
                        top: part.y * scale,
                        width: part.w * scale,
                        height: part.h * scale,
                        border: '1px solid #475569',
                        background: '#e0f2fe',
                        boxSizing: 'border-box',
                    }}
                    className="flex flex-col items-center justify-center overflow-hidden hover:bg-blue-300 transition-colors group z-10"
                    title={`${part.label} (${part.w}x${part.h})`}
                >
                    <div className="text-[10px] font-bold text-slate-800 truncate px-1 w-full text-center leading-tight">
                        {part.label}
                    </div>
                    <div className="text-[8px] text-slate-500 font-mono mt-0.5">
                        {Math.round(part.w)}x{Math.round(part.h)}
                    </div>
                    {part.rotated && (
                        <div className="absolute top-0 right-0 p-0.5 bg-yellow-100 rounded-bl text-yellow-700">
                             <RotateCw className="w-2.5 h-2.5" />
                        </div>
                    )}
                </div>
            ))}
            
            <div className="absolute -bottom-6 left-0 w-full text-center text-xs text-slate-400 font-mono">
                {sheet.w}mm
            </div>
            <div className="absolute -left-8 top-1/2 -translate-y-1/2 -rotate-90 text-xs text-slate-400 font-mono">
                {sheet.h}mm
            </div>
        </div>
    );
}

const container = document.getElementById('root');
if (container) {
  const root = createRoot(container);
  root.render(<App />);
}