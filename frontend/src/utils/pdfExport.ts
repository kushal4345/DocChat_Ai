/**
 * ============================================================================
 * PUBLICATION-GRADE PDF EXPORTER (Supports Rendered Mermaid SVG Diagrams!)
 * ============================================================================
 * Clones any rendered summary, study roadmap, or chat answer/conversation into
 * a clean light-mode A4 print sheet (with DocChat AI header, explicit safe hex
 * colors, and preserved Mermaid SVG diagrams), captures at 2x DPI via
 * `html-to-image`, paginates cleanly onto A4 pages with `jsPDF`, and triggers
 * an immediate `.pdf` file download.
 */

import { toPng } from 'html-to-image';
import { jsPDF } from 'jspdf';

export interface PdfExportOptions {
  filename: string;
  title: string;
  subtitle?: string;
}

function sanitizeFilename(name: string): string {
  const cleaned = name
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-zA-Z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 64);
  return `${cleaned || 'DocChat_Export'}.pdf`;
}

export async function exportElementToPdf(
  sourceEl: HTMLElement,
  options: PdfExportOptions,
): Promise<void> {
  // Create a clean, light-mode off-screen A4 print container (794px @ 96dpi)
  const wrapper = document.createElement('div');
  wrapper.style.position = 'fixed';
  wrapper.style.left = '-10000px';
  wrapper.style.top = '0';
  wrapper.style.width = '794px';
  wrapper.style.backgroundColor = '#ffffff';
  wrapper.style.color = '#0f172a';
  wrapper.style.padding = '36px 42px 44px 42px';
  wrapper.style.boxSizing = 'border-box';
  wrapper.style.fontFamily = 'Inter, system-ui, -apple-system, sans-serif';
  wrapper.style.lineHeight = '1.6';
  wrapper.setAttribute('data-theme', 'light');

  // Force crisp light-mode CSS custom properties inside the export sheet so dark-mode
  // sessions still produce a clean, printer-friendly editorial PDF!
  wrapper.style.setProperty('--bg-surface', '#ffffff');
  wrapper.style.setProperty('--bg-surface-2', '#f7f4ee');
  wrapper.style.setProperty('--bg-input', '#ffffff');
  wrapper.style.setProperty('--ink-primary', '#171412');
  wrapper.style.setProperty('--ink-secondary', '#524a42');
  wrapper.style.setProperty('--ink-muted', '#7c7267');
  wrapper.style.setProperty('--border-subtle', '#e3dbcc');
  wrapper.style.setProperty('--border-strong', '#cec3b0');
  wrapper.style.setProperty('--accent', '#d8431f');
  wrapper.style.setProperty('--accent-soft', '#fdf1ee');
  wrapper.style.setProperty('--border-accent', '#f4c5b8');
  wrapper.style.setProperty('--info', '#1e4fd6');
  wrapper.style.setProperty('--info-soft', '#eef3fe');
  wrapper.style.setProperty('--info-border', '#bfd2fb');
  wrapper.style.setProperty('--success', '#127a52');
  wrapper.style.setProperty('--success-soft', '#edf8f3');
  wrapper.style.setProperty('--success-border', '#a7dfc7');

  // Publication Header
  const header = document.createElement('div');
  header.style.borderBottom = '2px solid #d8431f';
  header.style.paddingBottom = '14px';
  header.style.marginBottom = '22px';
  header.style.display = 'flex';
  header.style.justifyContent = 'space-between';
  header.style.alignItems = 'flex-end';
  header.style.gap = '16px';

  const titleWrap = document.createElement('div');
  const brand = document.createElement('div');
  brand.textContent = 'DOCCHAT AI';
  brand.style.fontSize = '10px';
  brand.style.fontWeight = '700';
  brand.style.letterSpacing = '0.12em';
  brand.style.color = '#d8431f';
  brand.style.marginBottom = '4px';

  const h1 = document.createElement('div');
  h1.textContent = options.title;
  h1.style.fontSize = '20px';
  h1.style.fontWeight = '700';
  h1.style.color = '#0f172a';
  h1.style.lineHeight = '1.25';
  titleWrap.appendChild(brand);
  titleWrap.appendChild(h1);

  if (options.subtitle) {
    const sub = document.createElement('div');
    sub.textContent = options.subtitle;
    sub.style.fontSize = '12px';
    sub.style.color = '#475569';
    sub.style.marginTop = '4px';
    titleWrap.appendChild(sub);
  }

  const stamp = document.createElement('div');
  stamp.textContent = new Date().toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
  stamp.style.fontSize = '11px';
  stamp.style.color = '#64748b';
  stamp.style.whiteSpace = 'nowrap';

  header.appendChild(titleWrap);
  header.appendChild(stamp);
  wrapper.appendChild(header);

  // Clone content & remove UI-only buttons/toolbars marked `data-export-hide="true"`
  const clone = sourceEl.cloneNode(true) as HTMLElement;
  clone.querySelectorAll('[data-export-hide="true"]').forEach((node) => node.remove());
  // Auto-expand collapsible <details> Answer Keys so they are readable inside exported PDFs
  clone.querySelectorAll('[data-details-body="true"]').forEach((node) => {
    node.classList.remove('hidden');
    (node as HTMLElement).style.display = 'block';
  });
  clone.style.maxHeight = 'none';
  clone.style.overflow = 'visible';
  clone.style.color = '#171412';

  // Ensure any Mermaid SVGs scale cleanly inside the 710px printable width
  clone.querySelectorAll('svg').forEach((svg) => {
    svg.style.maxWidth = '100%';
    svg.style.height = 'auto';
  });

  wrapper.appendChild(clone);
  document.body.appendChild(wrapper);

  try {
    const dataUrl = await toPng(wrapper, {
      backgroundColor: '#ffffff',
      pixelRatio: 2,
      cacheBust: true,
    });

    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Failed to rasterize PDF snapshot'));
      img.src = dataUrl;
    });

    const pdf = new jsPDF({
      orientation: 'portrait',
      unit: 'mm',
      format: 'a4',
      compress: true,
    });

    const pageWidthMm = pdf.internal.pageSize.getWidth();
    const pageHeightMm = pdf.internal.pageSize.getHeight();
    const marginMm = 10;
    const footerSpaceMm = 8;
    const printableWidthMm = pageWidthMm - marginMm * 2;
    const printableHeightMm = pageHeightMm - marginMm * 2 - footerSpaceMm;

    const totalImgHeightMm = (img.height * printableWidthMm) / img.width;
    const totalPages = Math.max(1, Math.ceil(totalImgHeightMm / printableHeightMm));

    // Slice source canvas into crisp per-page strips so nothing overlaps margins/footers
    const pxPerMm = img.width / printableWidthMm;
    const sliceHeightPx = Math.floor(printableHeightMm * pxPerMm);

    for (let pageIdx = 0; pageIdx < totalPages; pageIdx += 1) {
      if (pageIdx > 0) pdf.addPage();

      const sy = pageIdx * sliceHeightPx;
      const sh = Math.min(sliceHeightPx, img.height - sy);
      if (sh <= 0) break;

      const sliceCanvas = document.createElement('canvas');
      sliceCanvas.width = img.width;
      sliceCanvas.height = sh;
      const ctx = sliceCanvas.getContext('2d');
      if (!ctx) break;
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, sliceCanvas.width, sliceCanvas.height);
      ctx.drawImage(img, 0, sy, img.width, sh, 0, 0, img.width, sh);

      const sliceDataUrl = sliceCanvas.toDataURL('image/png');
      const drawHeightMm = sh / pxPerMm;
      pdf.addImage(sliceDataUrl, 'PNG', marginMm, marginMm, printableWidthMm, drawHeightMm);

      // Subtle footer with page numbers
      pdf.setFontSize(8.5);
      pdf.setTextColor(120, 130, 145);
      pdf.text(
        `Generated by DocChat AI  ·  Page ${pageIdx + 1} of ${totalPages}`,
        pageWidthMm / 2,
        pageHeightMm - 6,
        { align: 'center' },
      );
    }

    pdf.save(sanitizeFilename(options.filename));
  } finally {
    document.body.removeChild(wrapper);
  }
}
