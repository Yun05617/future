// A rounded lens texture displaces the backdrop only in a narrow band at its
// edge. Browsers without SVG backdrop filters keep the blur and specular rim.
function initOptics() {
    const dock = find('#input-dock');
    const areas = [sidebar, dock, find('#chat-status'), find('.tool-group'), find('#toggle-history')];
    let pending = 0;
    let pointer, lit;
    function dim() {
        lit?.style.removeProperty('--x');
        lit?.style.removeProperty('--y');
        lit = null;
    }
    function reflect() {
        pending = 0;
        const node = pointer.target.closest('.lens, #history-sidebar, #new-chat, #send-message, #voice-orb, #history-list label');
        if (lit !== node) dim();
        if (!node || reduce.matches) return;
        lit = node;
        const bounds = node.getBoundingClientRect();
        node.style.setProperty('--x', (pointer.clientX - bounds.left) + 'px');
        node.style.setProperty('--y', (pointer.clientY - bounds.top) + 'px');
    }
    const highlight = e => {
        pointer = e;
        if (!pending) pending = requestAnimationFrame(reflect);
    };
    on(workspace, 'pointermove', highlight);
    on(workspace, 'pointerdown', highlight);
    on(workspace, 'pointerleave', () => { cancelAnimationFrame(pending); pending = 0; dim(); });
    const quiet = matchMedia('(prefers-reduced-transparency: reduce), (forced-colors: active)');
    if (!CSS.supports('backdrop-filter','url("#rim") blur(2px)') || quiet.matches) return;
    const ns = 'http://www.w3.org/2000/svg';
    const defs = document.createElementNS(ns, 'defs');
    find('.icon-library').append(defs);
    const filters = new Map();
    const make = (tag, attrs) => {
        const el = document.createElementNS(ns, tag);
        for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
        return el;
    };
    function lens(node, id) {
        const w = node.clientWidth, h = node.clientHeight;
        if (!w || !h) return;
        const r = Math.min(h / 2, w / 2, parseFloat(getComputedStyle(node).borderTopLeftRadius));
        const key = [w,h,r].join('-');
        if (filters.get(node)?.key === key) return;
        const canvas = document.createElement('canvas');
        // One texture per size, capped at 512px. Flat grey has zero displacement.
        const scale = Math.min(1,512/Math.max(w,h));
        const width = canvas.width = Math.ceil(w*scale);
        const height = canvas.height = Math.ceil(h*scale);
        const ctx = canvas.getContext('2d');
        const bitmap = ctx.createImageData(width,height);
        const band = Math.min(14, r*.55);
        for (let i=0; i<width*height; i++) {
            const x = (i%width+.5)/scale-w/2, y = (Math.floor(i/width)+.5)/scale-h/2;
            const dx = Math.max(0,Math.abs(x)-w/2+r), dy = Math.max(0,Math.abs(y)-h/2+r);
            const d = Math.hypot(dx,dy), edge = r-d;
            const mag = d && edge < band ? 118 * Math.pow(1-Math.max(0,edge)/band,2)/d : 0;
            bitmap.data[i*4] = 128-Math.sign(x)*dx*mag;
            bitmap.data[i*4+1] = 128-Math.sign(y)*dy*mag;
            bitmap.data[i*4+2] = 128;
            bitmap.data[i*4+3] = 255;
        }
        ctx.putImageData(bitmap,0,0);
        const filter = make('filter',{id, x:'0%', y:'0%', width:'100%', height:'100%', 'color-interpolation-filters':'sRGB'});
        filter.append(make('feImage',{href:canvas.toDataURL(),width:'100%',height:'100%',preserveAspectRatio:'none',result:'map'}));
        filter.append(make('feDisplacementMap',{'in':'SourceGraphic',in2:'map',scale:24,xChannelSelector:'R',yChannelSelector:'G'}));
        filters.get(node)?.filter.remove();
        defs.append(filter);
        filters.set(node,{key,filter});
        node.style.setProperty('--lens','url("#'+id+'")');
    }
    let timer;
    const resize = new ResizeObserver(() => {
        clearTimeout(timer);
        timer = setTimeout(() => areas.forEach((node,i) => lens(node,'lens-'+i)), 125);
    });
    areas.forEach(node => resize.observe(node));
    controller.signal.addEventListener('abort', () => {
        resize.disconnect();
        clearTimeout(timer);
        cancelAnimationFrame(pending);
        defs.remove();
    });
}
