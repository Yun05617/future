const frame = element.querySelector('#companion-avatar');
const audio = element.querySelector('#reply-audio');
const base = frame.querySelector('.character-base');
const talk = frame.querySelector('.character-talk');
const blink = frame.querySelector('.character-blink');
const nameLabel = frame.querySelector('.character-name'); // 目前使用者
const config = JSON.parse(element.querySelector('#character-config').dataset.config);
const controller = new AbortController();
const options = {signal:controller.signal};
let currentName = '未知使用者';
let audioFrame = 0;
let audioContext = null;
let analyser = null;

function rootScope() {
    const host = document.querySelector('gradio-app');
    return host && host.shadowRoot ? host.shadowRoot : document;
}
function setCharacter(requestedName) {
    const nextName = Object.hasOwn(config, requestedName) ? requestedName : '未知使用者';
    if (nextName === currentName && base.src) return;
    currentName = nextName;
    const character = config[nextName];
    base.src = character.base; talk.src = character.talk; blink.src = character.blink;
    nameLabel.textContent = nextName;
    frame.dataset.character = nextName;
}
function setState(state) {
    frame.dataset.avatarState = state;
    const parent = element.closest('#workspace');
    if (parent) parent.dataset.playback = state;
    if (state !== 'speaking') talk.style.opacity = '0';
}
function setEmotion(value) {
    frame.dataset.emotion = (value || '未分析').replace(/\s+\(\d+(?:\.\d+)?%\)$/, '');
}
function setAudioLevel(level) {
    const safeLevel = Math.max(0, Math.min(1, Number(level) || 0));
    talk.style.opacity = frame.dataset.avatarState === 'speaking' && safeLevel > .08
        ? String(Math.min(1, .2 + safeLevel * 1.15)) : '0';
}
function scheduleBlink() {
    const delay = 2600 + Math.random() * 2600;
    window.setTimeout(() => {
        if (!element.isConnected) return;
        if (!reduce.matches && frame.dataset.avatarState !== 'speaking') {
            blink.style.opacity = '1';
            window.setTimeout(() => { blink.style.opacity = '0'; }, 145);
        }
        scheduleBlink();
    }, delay);
}
function stopAudioAnimation() {
    if (audioFrame) cancelAnimationFrame(audioFrame);
    audioFrame = 0; setAudioLevel(0);
}
function animateAudioLevel() {
    if (frame.dataset.avatarState !== 'speaking') { stopAudioAnimation(); return; }
    let level = .45 + Math.sin(performance.now() / 95) * .2;
    if (analyser) {
        const data = new Uint8Array(analyser.fftSize);
        analyser.getByteTimeDomainData(data);
        let sum = 0;
        for (const sample of data) { const normalized = (sample - 128) / 128; sum += normalized * normalized; }
        level = Math.min(1, Math.sqrt(sum / data.length) * 8);
    }
    setAudioLevel(level);
    audioFrame = requestAnimationFrame(animateAudioLevel);
}
function stopSpeech() {
    audio.pause();
    if (audio.hasAttribute('src')) {
        audio.removeAttribute('src');
        audio.load();
    }
    stopAudioAnimation();
    setState('ready');
}
audio.addEventListener('playing', () => {
    setState('speaking');
    if (!analyser && audioContext?.state === 'running') {
        try {
            const analyserNode = audioContext.createAnalyser();
            analyserNode.fftSize = 256;
            audioContext.createMediaElementSource(audio).connect(analyserNode);
            analyserNode.connect(audioContext.destination);
            analyser = analyserNode;
        } catch (_) { /* The regular audio player can still speak without an analyser. */ }
    }
    stopAudioAnimation();
    animateAudioLevel();
}, options);
for (const eventName of ['pause', 'ended', 'error']) {
    audio.addEventListener(eventName, () => {
        if (frame.dataset.avatarState === 'speaking') {
            stopAudioAnimation();
            setState('ready');
        }
    }, options);
}
function syncModel() {
    const scope = rootScope();
    const status = scope.querySelector('#chat-status');
    if (!status) return;
    const user = status.querySelector('#current-user .metric-reading');
    const mood = status.querySelector('#current-emotion .metric-reading');
    if (user) setCharacter(user.textContent.trim());
    if (mood) setEmotion(mood.textContent.trim());
}
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
setCharacter(currentName); setState('ready'); scheduleBlink(); syncModel();
// Only poll during Gradio's initial mount. Subsequent changes use the observer.
const scanTimer = window.setInterval(syncModel, 200);
window.setTimeout(() => clearInterval(scanTimer), 1300);
window.addEventListener('companion-turn-start', event => {
    stopSpeech();
    hideReplay();
    try {
        audioContext ||= new AudioContext();
        audioContext.resume().catch(() => {});
    } catch (_) { /* The regular audio player handles autoplay. */ }
    setState(event.detail.voice ? 'listening' : 'thinking');
}, options);
window.addEventListener('companion-speech-reset', () => { stopSpeech(); hideReplay(); }, options);
window.addEventListener('companion-speech-ready', event => {
    stopSpeech();
    syncModel();
    if (!event.detail.file?.url || muted || !awaitingPlayback) return;
    awaitingPlayback = false;
    audio.src = event.detail.file.url;
    audio.play().catch(error => {
        if (error.name !== 'AbortError') showReplay();
    });
}, options);
const observer = new MutationObserver(mutations => {
    if (!element.isConnected) {
        controller.abort();
        observer.disconnect();
        clearInterval(scanTimer);
        stopSpeech();
        audioContext?.close().catch(() => {});
        return;
    }
    if (mutations.some(m => m.target.closest?.('#chat-status'))) {
        clearInterval(scanTimer);
        syncModel();
    }
});
observer.observe(rootScope(), {childList:true, subtree:true, characterData:true});
