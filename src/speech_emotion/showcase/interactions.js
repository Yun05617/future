// This code shares the companion component's lifetime and abort signal.
const workspace = element.closest('#workspace');
const find = selector => workspace.querySelector(selector);
const on = (node, type, fn) => node.addEventListener(type, fn, options);
const narrow = matchMedia('(max-width: 860px)');
let sidebar = find('#history-sidebar');
const main = find('#chat-main');
let sheet = find('#analysis-sheet');
const historyToggle = find('#toggle-history');
const inspector = find('#inspect');
const sound = find('#sound-toggle');
const replay = find('#play-audio');
const portrait = find('#portrait');
const dialog = find('#confirm-delete');
let muted = false, awaitingPlayback = false, recordClock = 0, transferTimer = 0;
let pressedDelete = false, returnTo = null;
let draft = '';
let selectionRect = null;
const scrim = document.createElement('div');
scrim.id = 'sheet-scrim';
workspace.append(scrim);
const text = (node, value) => { if (node && node.textContent !== value) node.textContent = value; };
const sendButton = () => find('#send-message');
const textarea = () => find('#message-box textarea');
const recorder = () => find('#browser-recorder-frame')?.contentWindow;
function showReplay() { replay.hidden = false; }
function hideReplay() { replay.hidden = true; }
on(replay, 'click', () => {
    audioContext?.resume().catch(() => {});
    audio.play().then(hideReplay).catch(showReplay);
});
on(sound, 'click', () => {
    muted = !muted;
    sound.setAttribute('aria-pressed', String(!muted));
    sound.title = muted ? '開啟自動播放' : '關閉自動播放';
    sound.querySelector('use').setAttribute('href', muted ? '#i-mute' : '#i-volume');
    if (muted) { awaitingPlayback = false; stopSpeech(); hideReplay(); }
});

function expandPortrait(large) {
    frame.dataset.large = String(large);
    portrait.setAttribute('aria-expanded', String(large));
}
on(portrait, 'click', () => expandPortrait(frame.dataset.large !== 'true'));
on(document, 'pointerdown', event => {
    if (frame.dataset.large === 'true' && !event.composedPath().includes(frame)) expandPortrait(false);
});
function panel(name, source) {
    const history = name === 'history';
    const analysis = name === 'analysis';
    const drawer = history && narrow.matches;
    if (source && (analysis || drawer)) returnTo = source;
    workspace.toggleAttribute('data-drawer', drawer);
    workspace.toggleAttribute('data-analysis', analysis);
    if (name === 'history' && !narrow.matches) workspace.toggleAttribute('data-folded');
    const hidden = narrow.matches ? !drawer : workspace.hasAttribute('data-folded');
    historyToggle.setAttribute('aria-expanded', String(!hidden));
    inspector.setAttribute('aria-expanded', String(analysis));
    sidebar.inert = hidden || analysis;
    main.inert = analysis || drawer;
    if (sheet) sheet.inert = !analysis;
    if (analysis) sheet.scrollTop = 0;
    if (analysis || drawer) {
        const close = find(analysis ? '#close-sheet' : '#close-history');
        requestAnimationFrame(() => close?.focus({preventScroll:true}));
    } else if (returnTo) {
        returnTo.focus({preventScroll:true});
        returnTo = null;
    } else if (hidden && sidebar.contains(document.activeElement)) {
        historyToggle.focus({preventScroll:true});
    }
}
function closePanels() { panel(''); }
on(historyToggle, 'click', () => panel('history', historyToggle));
on(inspector, 'click', () => panel('analysis', inspector));
on(scrim, 'click', closePanels);
on(narrow, 'change', closePanels);
on(document, 'keydown', event => {
    if (dialog.open || event.isComposing) return;
    if (event.key === 'Escape') {
        if (find('[aria-expanded="true"][role="combobox"]')) return;
        if (frame.dataset.large === 'true') expandPortrait(false);
        else closePanels();
    }
    const active = workspace.hasAttribute('data-analysis') ? sheet :
        workspace.hasAttribute('data-drawer') ? sidebar : null;
    if (event.key === 'Tab' && active) {
        const controls = [...active.querySelectorAll('button:not(:disabled),a,input,textarea')]
            .filter(el => el.tabIndex >= 0 && el.getClientRects().length);
        const first = controls[0], last = controls.at(-1);
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    }
});
on(dialog, 'close', () => {
    if (dialog.returnValue !== 'delete') return;
    pressedDelete = true;
    find('#delete-history').click();
    pressedDelete = false;
});
workspace.addEventListener('click', e => {
    const command = e.target.closest('button,#history-list label');
    if (!command) return;
    if ((command.id === 'send-message' && !canSend()) ||
        (workspace.hasAttribute('data-busy') && command.matches('#new-chat,#clear-chat,#history-list label,#delete-history'))) {
        e.stopImmediatePropagation();
        e.preventDefault();
        return;
    }
    if (command.id === 'delete-history' && !pressedDelete) {
        e.stopImmediatePropagation();
        e.preventDefault();
        if (find('#history-list input:checked')) {
            dialog.returnValue = 'keep';
            dialog.showModal();
        }
        return;
    }
    if (command.matches('#history-list label') && !reduce.matches && !narrow.matches) {
        const origin = find('#history-list label.selected');
        selectionRect = origin && origin !== command ? origin.getBoundingClientRect() : null;
    }
    if (command.id === 'close-history') panel(narrow.matches ? '' : 'history');
    if (command.id === 'close-sheet') closePanels();
    if (command.id === 'discard' && !workspace.hasAttribute('data-busy')) cancelFile();
    if (command.id === 'voice-orb') {
        if (workspace.hasAttribute('data-file')) sendButton().click();
        else recorder()?.document.querySelector('#record')?.click();
    }
    if (command.matches('#new-chat,#clear-chat,#delete-history')) closePanels();
    if (command.id === 'new-chat' && !narrow.matches) textarea()?.focus();
}, {...options,capture:true});
on(workspace, 'change', event => {
    if (event.target.matches('#history-list input') && narrow.matches) closePanels();
});
on(workspace, 'keydown', event => {
    if (!event.target.matches('#message-box textarea') || event.key !== 'Enter' || event.shiftKey ||
        event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (canSend()) sendButton().click();
});
function canSend() {
    return !workspace.matches('[data-busy],[data-recording],[data-transfer]') &&
        !!(textarea()?.value.trim() || workspace.hasAttribute('data-file'));
}
function refreshControls() {
    const recording = workspace.hasAttribute('data-recording');
    const blocked = workspace.matches('[data-busy],[data-transfer]');
    const attached = workspace.hasAttribute('data-file');
    const rec = find('#browser-recorder');
    if (rec) rec.inert = attached || blocked;
    const upload = find('#upload-input');
    if (upload) upload.inert = recording || attached || blocked;
    const send = sendButton();
    if (send) send.setAttribute('aria-disabled', String(!canSend()));
    const orb = find('#voice-orb');
    if (orb) {
        orb.disabled = blocked;
        orb.title = recording ? '停止錄音' : attached ? '送出音檔' : '開始錄音';
        orb.setAttribute('aria-label', orb.title);
    }
    const working = workspace.hasAttribute('data-busy');
    const title = recording ? '正在聆聽' : working ? '正在思考…' :
        attached ? '音檔已就緒' : '今天想聊些什麼？';
    text(find('.greeting h2'), title);
    text(find('.greeting p'), recording ? '再點一次聲波即可停止錄音' :
        working ? '正在準備回覆' :
        attached ? '輕點聲波或送出鍵，開始分析' :
        '輕點聲波開始錄音，或直接輸入訊息');
    const state = recording ? '錄音中' : workspace.hasAttribute('data-busy') ? '正在思考' :
        workspace.dataset.playback === 'speaking' ? '正在播放' : '本機模式';
    text(find('#live-state'), state);
}
on(workspace, 'input', event => {
    if (event.target === textarea()) refreshControls();
});
// Play the local Blob only on request. Keep it separate from reply speech.
const sample = new Audio();
sample.preload = 'none';
const listenBack = () => find('#listen-back');
let previewURL = '', quietInput = false;
function clearSample() {
    if (!previewURL) return;
    sample.pause();
    sample.removeAttribute('src');
    sample.load();
    URL.revokeObjectURL(previewURL);
    previewURL = '';
    quietInput = false;
    if (listenBack()) listenBack().hidden = true;
}
on(sample, 'playing', () => text(listenBack(), '停止'));
on(sample, 'pause', () => text(listenBack(), '試聽'));
function capture(state, message) {
    clearInterval(recordClock);
    clearTimeout(transferTimer);
    const recording = state === 'recording';
    const pending = state === 'uploading' || state === 'request';
    workspace.toggleAttribute('data-recording', recording);
    workspace.toggleAttribute('data-transfer', pending);
    workspace.toggleAttribute('data-feedback', state !== 'idle');
    if (state === 'idle' || state === 'error' || state === 'request') clearSample();
    if (state === 'request') {
        awaitingPlayback = false;
        stopSpeech();
        hideReplay();
    }
    if (listenBack()) listenBack().hidden = state !== 'ready' || !previewURL;
    const status = find('#voice-input-status');
    if (recording) status.title = message || '';
    if (state === 'idle' || state === 'request') status.title = '';
    text(status, recording ? '錄音中' : message || '');
    const time = find('#record-time');
    text(time, '');
    if (recording) {
        const start = Date.now();
        const update = () => {
            const s = Math.floor((Date.now() - start) / 1000);
            text(time, Math.floor(s / 60) + ':' + String(s % 60).padStart(2,'0'));
        };
        update();
        recordClock = setInterval(update, 400);
    }
    if (state === 'uploading') transferTimer = setTimeout(() => {
        capture('error', '音檔處理逾時，請重新選擇。');
    }, 60000);
    refreshControls();
}
function cancelFile() {
    recorder()?.dispatchEvent(new Event('cancel-capture'));
    workspace.toggleAttribute('data-file', false);
    find('#discard-file')?.click();
    capture('idle');
}
on(window, 'voice-capture', event => {
    const {state, message, preview, quiet} = event.detail;
    if (preview) {
        clearSample();
        previewURL = URL.createObjectURL(preview);
        sample.src = previewURL;
        quietInput = quiet;
        text(listenBack(), '試聽');
    }
    capture(state, message);
});
on(window, 'attachment-change', event => {
    const {file, source} = event.detail;
    if (file) {
        workspace.dataset.file = source;
        if (source !== 'audio-input') clearSample();
        const recorded = quietInput ? '音量偏小，建議先試聽' : '錄音已完成';
        capture('ready', source === 'audio-input' ? recorded : file.orig_name || '已選取音檔');
    } else if (workspace.dataset.file === source) {
        workspace.toggleAttribute('data-file', false);
        capture('idle');
    }
});
workspace.addEventListener('change', event => {
    if (event.target.matches('#upload-input input[type=file]') && event.target.files.length)
        capture('uploading', '正在載入音檔…');
}, {...options,capture:true});
on(window, 'companion-turn-start', () => {
    clearSample();
    awaitingPlayback = true;
    draft = textarea()?.value || '';
    workspace.toggleAttribute('data-busy', true);
    refreshControls();
});
on(window, 'turn-done', event => {
    workspace.toggleAttribute('data-busy', false);
    if (!event.detail.error && textarea()?.value === draft) {
        textarea().value = '';
        textarea().dispatchEvent(new Event('input', {bubbles:true}));
    }
    refreshControls();
});
on(window, 'companion-speech-reset', () => {
    awaitingPlayback = false;
    workspace.toggleAttribute('data-busy', false);
    recorder()?.dispatchEvent(new Event('cancel-capture'));
    refreshControls();
});

// Preserve Gradio's accessible radio inputs and original text for the archive.
function renderList() {
    const selected = find('#history-list input:checked');
    const item = selected?.closest('label');
    if (selectionRect && item && item.classList.contains('selected')) {
        // Move just the translucent highlight. The rows and native controls stay still.
        const offset = selectionRect.top - item.getBoundingClientRect().top;
        selectionRect = null;
        if (Math.abs(offset) > 1 && Math.abs(offset) < sidebar.clientHeight) {
            const highlight = document.createElement('span');
            highlight.className = 'moving-highlight';
            highlight.setAttribute('aria-hidden', 'true');
            item.append(highlight);
            const slide = highlight.animate([
                {transform:'translateY(' + offset + 'px) scale(.98, .91)', opacity:.8},
                {transform:'translateY(' + offset * .3 + 'px) scale(.97, 1.2)', offset:.36},
                {transform:'translateY(0) scale(1,1)', opacity:1}
            ], {duration:380, easing:'cubic-bezier(.18,.75,.24,1)'});
            slide.onfinish = slide.oncancel = () => highlight.remove();
        }
    }
    const title = item?.querySelector('span')?.textContent || '';
    const firstMessage = find('#showcase-chat .user-row .message-content')?.textContent.trim();
    text(find('#conversation-title'), title.split(' · ').slice(1).join(' · ') || firstMessage?.slice(0,24) || '新對話');
    const del = find('#delete-history');
    if (del) del.disabled = !selected;
    for (const label of workspace.querySelectorAll('#history-list label')) {
        const raw = label.querySelector('span')?.textContent || '';
        const caption = label.querySelector('span');
        if (!caption || (label.title === raw && caption.dataset.title)) continue;
        const [speaker, ...rest] = raw.split(' · ');
        label.title = raw;
        label.dataset.title = rest.join(' · ') || '新對話';
        caption.dataset.title = label.dataset.title;
        label.dataset.speaker = speaker;
    }
}
function mount() {
    if (!element.isConnected) return;
    if (!['#analysis-sheet','#history-list','#showcase-chat','#upload-input','#send-message','.icon-library','#voice-orb','#listen-back'].every(find)) { requestAnimationFrame(mount); return; }
    sidebar = find('#history-sidebar');
    sheet = find('#analysis-sheet');
    on(sheet, 'scroll', () => find('#sheet-header').toggleAttribute('data-scrolled', sheet.scrollTop > 4));
    const notice = find('#correction-note');
    if (notice) {
        notice.setAttribute('role','status');
        const feedback = new MutationObserver(() => {
            if (workspace.hasAttribute('data-analysis') && notice.textContent.trim())
                notice.scrollIntoView({block:'nearest', behavior:reduce.matches ? 'instant' : 'smooth'});
        });
        feedback.observe(notice, {childList:true,subtree:true,characterData:true});
        controller.signal.addEventListener('abort', () => feedback.disconnect(), {once:true});
    }
    sheet.setAttribute('role','dialog');
    sheet.setAttribute('aria-labelledby','sheet-title');
    sheet.setAttribute('aria-modal','true');
    on(listenBack(), 'click', () => {
        if (!previewURL) return;
        if (!sample.paused) {
            sample.pause();
            sample.currentTime = 0;
            return;
        }
        sample.play().catch(error => {
            if (previewURL && error.name !== 'AbortError')
                text(find('#voice-input-status'), '無法試聽，請重新錄音');
        });
    });
    const bind = () => {
        const upload = find('#upload-input button.upload-container');
        if (upload && !upload.title) {
            upload.title = '上傳音檔';
            upload.setAttribute('aria-label','上傳音檔');
        }
        renderList();
        refreshControls();
    };
    // Gradio scopes CSS rules, including @property. Register this angle once
    // on the document so the rim sweeps smoothly across both glass engines.
    try {
        CSS.registerProperty?.({name:'--voice-turn',syntax:'<angle>',inherits:true,initialValue:'0deg'});
    } catch (error) {
        if (error.name!=='InvalidModificationError') console.warn('Static edge light', error);
    }
    const light = document.createElement('div');
    light.className = 'voice-light';
    light.setAttribute('aria-hidden','true');
    workspace.append(light);
    const updates = new MutationObserver(bind);
    updates.observe(find('#history-list'), {childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:['aria-checked']});
    updates.observe(find('#upload-input'), {childList:true,subtree:true});
    updates.observe(find('#showcase-chat .wrapper') || find('#showcase-chat'), {childList:true,subtree:true});
    updates.observe(workspace, {attributes:true,attributeFilter:['data-playback']});
    controller.signal.addEventListener('abort', () => {
        updates.disconnect();
        clearInterval(recordClock);
        clearTimeout(transferTimer);
        clearSample();
        light.remove();
        scrim.remove();
    });
    closePanels();
    bind();
    initOptics();
    mountLiquidGlass();
    // When the window folds, keep a conversation pinned to the latest reply
    // only if the reader was already at the bottom.
    const chat = find('#showcase-chat .bubble-wrap');
    if (chat) {
        let atEnd = true;
        on(chat, 'scroll', () => { atEnd = chat.scrollHeight - chat.clientHeight - chat.scrollTop < 40; });
        const resizeChat = new ResizeObserver(() => {
            if (atEnd) chat.scrollTop = chat.scrollHeight;
        });
        resizeChat.observe(chat);
        controller.signal.addEventListener('abort', () => resizeChat.disconnect());
    }
}
requestAnimationFrame(mount);
