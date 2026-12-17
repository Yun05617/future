// Browser-only bridge to robinWongM/liquid-glass. Each canvas contains just
// a section of the wallpaper and a material. Text, inputs and microphone stay
// in the DOM, never in a canvas capture. See vendor/liquid-glass/README.md.
const rendererURL = "@glass_renderer";
async function mountLiquidGlass() {
    const contrast = matchMedia('(forced-colors: active), (prefers-contrast: more), (prefers-reduced-transparency: reduce)');
    const dark = matchMedia('(prefers-color-scheme: dark)');
    const signal = controller.signal;
    workspace.dataset.glassEngine = 'css';
    let api;
    try {
        api = await import(rendererURL);
    } catch (error) {
        console.warn('[chat glass] keeping CSS surfaces', error);
        return;
    }
    if (signal.aborted) return;
    const supported = api.htmlInCanvasSupported();
    const orb = find('#voice-orb');
    const dock = find('#input-dock');
    const scenes = new Map();
    let active = null;
    bindPressMotion(api);
    bindVoiceMotion(api, orb, scenes);
    if (!supported || !navigator.gpu?.requestAdapter) return;
    // Reserve headroom for specular edges on almost-white stone. The upstream
    // default clear material boosts whites beyond 1 and clips the mineral detail.
    const base = api.IOS26_5;
    const clear = base.variants.clear;
    const platform = {...base, variants:{...base.variants, clear:{...clear, inputs:(input, size)=>({
        ...clear.inputs(input, size),
        inputFaceColorMatrixWhite:dark.matches ? 1.06 : .954,
        inputFaceColorMatrixBlack:dark.matches ? .06 : .005,
        inputFaceColorMatrixSaturation:.98,
        inputBlurRadius:1.6
    })}}};
    let closed = false;
    const chat = find('#showcase-chat');
    const bubbles = new Set();
    let frame = 0;
    function detach(node) {
        const scene = scenes.get(node);
        if (!scene) return;
        scenes.delete(node);
        bubbles.delete(node);
        positions.unobserve(node);
        scene.renderer?.destroy();
        scene.canvas.remove();
        node.removeAttribute('data-material');
    }
    // Keep GPU usage independent of conversation length. Gradio may recreate
    // rows after a save or a history selection, even if their text is equal.
    function refreshSurfaces() {
        frame = 0;
        if (closed || signal.aborted) return;
        const bounds = chat.getBoundingClientRect();
        const visible = [];
        for (const row of chat.querySelectorAll('.message-row .message:is(.user,.bot)')) {
            const box = row.getBoundingClientRect();
            if (box.height > 0 && box.height < 1800 && box.top < bounds.bottom && box.bottom > bounds.top)
                visible.push(row);
            if (visible.length >= 6) break;
        }
        for (const row of bubbles) if (!visible.includes(row)) detach(row);
        for (const row of visible) {
            if (bubbles.has(row)) continue;
            bubbles.add(row);
            attach(row, 24, 'clear', false).catch(error=>{ if (bubbles.has(row)) fail(error); });
        }
        layout();
    }
    function schedule() {
        if (!closed && !frame) frame = requestAnimationFrame(refreshSurfaces);
    }
    const messages = new MutationObserver(schedule);
    on(chat, 'animationend', schedule);
    const resized = new ResizeObserver(schedule);
    chat.addEventListener('scroll', schedule, {capture:true, passive:true, signal});
    on(sheet, 'scroll', () => {
        sheet.style.setProperty('--sheet-y', sheet.scrollTop+'px');
    });
    function stop() {
        closed = true;
        active = null;
        messages.disconnect();
        resized.disconnect();
        cancelAnimationFrame(frame);
        frame = 0;
        for (const node of scenes.keys()) detach(node);
        workspace.dataset.glassEngine = 'css';
    }
    function fail(error) {
        if (closed) return;
        console.warn('[chat glass] using fallback', error);
        stop();
    }
    function layout() {
        const rect = workspace.getBoundingClientRect();
        for (const [node, scene] of scenes) {
            if (!node.offsetWidth || !node.offsetHeight) continue;
            const box = scene.canvas.getBoundingClientRect();
            const key = [Math.round(rect.left-box.left),Math.round(rect.top-box.top),rect.width,rect.height,dark.matches].join('/');
            if (key === scene.key) continue;
            scene.key = key;
            Object.assign(scene.wall.style, {
                left:Math.round(rect.left-box.left)+'px', top:Math.round(rect.top-box.top)+'px',
                width:rect.width+'px', height:rect.height+'px',
            });
            scene.renderer?.invalidate();
        }
    }
    const positions = new ResizeObserver(layout);
    async function attach(node, radius, variant, interactive) {
        if (!node || scenes.has(node)) return;
        const canvas = document.createElement('canvas');
        canvas.setAttribute('layoutsubtree','');
        canvas.setAttribute('content','drawable');
        canvas.setAttribute('aria-hidden','true');
        canvas.className = 'lg-canvas';
        const page = document.createElement('div');
        page.className = 'lg-scene';
        page.setAttribute('drawable','');
        const wall = document.createElement('div');
        wall.className = 'lg-wall';
        const lens = document.createElement('div');
        lens.className = 'lg-glass';
        lens.setAttribute('drawable','');
        const record = {el:lens, kind:'glass', variant, radius, interactive,
            corner:radius==='circle' ? 'circular' : 'continuous'};
        if (node === orb) record.motion = {shape: [1,1], scale:[1,1], translation:[0,0]};
        const scene = {canvas, wall, record};
        page.append(wall, lens);
        canvas.append(page);
        node.prepend(canvas);
        scenes.set(node, scene);
        positions.observe(node);
        layout();
        let renderer;
        const source = {
            root:()=>page, glasses:()=>[record], dark:()=>dark.matches, platform:()=>platform,
            drawn:()=>{
                const reveal = () => {
                    if (closed || scenes.get(node)!==scene) return;
                    if (!renderer || renderer.stats.pending) return requestAnimationFrame(reveal);
                    if (node === orb) orb.dispatchEvent(new Event('surface-ready'));
                    node.dataset.material = 'glass';
                    workspace.dataset.glassEngine = 'webgpu';
                };
                requestAnimationFrame(reveal);
            },
            failed:error=>queueMicrotask(()=>{ if (scenes.get(node)===scene) fail(error); }),
        };
        renderer = await api.GlassRenderer.create(canvas,source);
        if (closed || scenes.get(node)!==scene) return renderer.destroy();
        scene.renderer = renderer;
        renderer.invalidate();
    }
    function start() {
        if (contrast.matches || signal.aborted) return;
        closed = false;
        messages.observe(chat, {subtree:true,childList:true});
        resized.observe(chat);
        schedule();
        Promise.all([
            attach(sidebar, 30, 'regular', false),
            attach(sheet, 32, 'regular', false),
            attach(find('#new-chat'), 'capsule', 'clear', true),
            attach(find('#save-correction'), 'capsule', 'clear', true),
            attach(orb,'capsule','clear',true),
            attach(dock,'capsule','clear',true),
            attach(find('#chat-status'),'capsule','regular',false),
            attach(find('.tool-group'),'capsule','regular',true)
        ]).catch(fail);
    }
    function release(e) {
        if (!active || (e.pointerId != null && e.pointerId!==active.pointer)) return;
        const {renderer,record} = active.scene;
        if (!closed) renderer?.touch(record,'up',e.clientX||0,e.clientY||0,performance.now());
        active = null;
    }
    on(workspace,'pointerdown',e=>{
        if (e.button!==0 || !e.isPrimary || reduce.matches) return;
        const node = e.target.closest('[data-material]');
        const scene = scenes.get(node);
        if (!scene?.record.interactive || !scene.renderer || node.disabled) return;
        active = {pointer:e.pointerId,scene};
        scene.renderer.touch(scene.record,'down',e.clientX,e.clientY,e.timeStamp);
    });
    on(window,'pointermove',e=>{
        if (!closed && active && active.pointer===e.pointerId)
            active.scene.renderer.touch(active.scene.record,'move',e.clientX,e.clientY,e.timeStamp);
    });
    for (const type of ['pointerup','pointercancel','blur']) on(window,type,release);
    positions.observe(workspace);
    positions.observe(main);
    positions.observe(find('#chat-content'));
    on(workspace,'transitionend',e=>{
        if (e.target===sidebar || e.target===dock || e.target===sheet || bubbles.has(e.target)) layout();
    });
    on(dark,'change',layout);
    on(contrast,'change',()=>{stop();start();});
    signal.addEventListener('abort',()=>{positions.disconnect();stop();},{once:true});
    start();
}
// Animate only the lens outline. The focus target and the text beneath it do
// not move, even when the microphone is stopped halfway through the spring.
function bindVoiceMotion(api, orb, scenes) {
    let frame = 0;
    let spring = api.fluidSpring([1,1]);
    const draw = () => {
        const [width, height] = spring.offset;
        const scene = scenes.get(orb);
        if (scene?.renderer) {
            scene.record.motion.shape = spring.offset;
            scene.renderer.invalidate();
        }
        orb.toggleAttribute('data-shaping', width!==1);
        orb.style.setProperty('--inset-x', (50*(1-width))+'%');
        orb.style.setProperty('--inset-y', (50*(1-height))+'%');
    };
    const update = () => {
        cancelAnimationFrame(frame);
        const open = workspace.hasAttribute('data-recording') && !reduce.matches;
        const target = open ? [1.5,.79] : [1,1];
        const start = performance.now();
        spring = api.fluidSpring(spring.offset,target,{response:.41,dampingFraction:.72,blendDuration:0});
        const tick = now => {
            const dt = (now-start)/1000;
            if (dt>=.7 || reduce.matches) spring = api.fluidSpring(target);
            else {
                spring = api.advanceFluid(spring,dt);
                frame = requestAnimationFrame(tick);
            }
            draw();
        };
        tick(start);
    };
    const observer = new MutationObserver(update);
    observer.observe(workspace,{attributes:true,attributeFilter:['data-recording']});
    on(reduce,'change',update);
    on(orb,'surface-ready',draw);
    controller.signal.addEventListener('abort',()=>{observer.disconnect();cancelAnimationFrame(frame);},{once:true});
    if (workspace.hasAttribute('data-recording')) update();
}

// A small amount of the upstream Flex motion on controls outside the GPU layer.
function bindPressMotion(api) {
    let finish;
    const up = e => finish?.(e.pointerId);
    for (const type of ['pointerup','pointercancel','blur']) on(window,type,up);
    on(workspace,'pointerdown',e=>{
        const button = e.target.closest('#new-chat,#send-message,#toggle-history,#close-history,#close-sheet,#save-correction,#clear-chat,#delete-history,#history-list label,#play-audio,#portrait,#archive-controls a');
        if (!button || e.button!==0 || !e.isPrimary || button.disabled ||
            button.getAttribute('aria-disabled')==='true' || reduce.matches) return;
        finish?.();
        const b = button.getBoundingClientRect();
        const flex = new api.Flex([b.width,b.height],window.devicePixelRatio);
        flex.down([e.clientX-b.x,e.clientY-b.y],performance.now()/1000);
        const move = ev=>{
            if (ev.pointerId===e.pointerId) flex.move([ev.clientX-b.x,ev.clientY-b.y]);
        };
        window.addEventListener('pointermove',move,options);
        const key = button.dataset.flex = String(e.timeStamp);
        finish = id=>{
            if (id!=null && id!==e.pointerId) return;
            window.removeEventListener('pointermove',move);
            flex.up(performance.now()/1000);
            finish = null;
        };
        const tick = now=>{
            if (button.dataset.flex!==key) return;
            const state = flex.frame(now/1000,[0,0]);
            if (controller.signal.aborted || reduce.matches || !button.isConnected || (flex.idle && flex.settled)) {
                button.style.removeProperty('transform');
                delete button.dataset.flex;
                return;
            }
            const [x,y]=state.translation, [w,h]=state.scale;
            button.style.transform='translate('+x*.38+'px,'+y*.38+'px) scale('+(1+.38*(w-1))+','+(1+.38*(h-1))+')';
            requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    });
}
