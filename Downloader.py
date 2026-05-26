import re, sys, time, csv, io, math, threading, itertools, warnings, json
from pathlib import Path

_miss = []
try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.common.exceptions import (
        NoSuchElementException, TimeoutException, WebDriverException,
        StaleElementReferenceException, ElementNotInteractableException,
    )
except ImportError:
    _miss.append("selenium")

try:
    from webdriver_manager.chrome import ChromeDriverManager
    from selenium.webdriver.chrome.service import Service as ChromeService
    _wdm = True
except ImportError:
    _wdm = False

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    _miss.append("requests")

try:
    from bs4 import BeautifulSoup
except ImportError:
    _miss.append("beautifulsoup4")

warnings.filterwarnings("ignore")
if _miss:
    sys.exit(f"\n  Missing packages. Run:\n    pip install {' '.join(_miss)} webdriver-manager lxml\n")

                                                                                
_UTF8_OK = (sys.stdout.encoding or "").lower().replace("-", "") in ("utf8", "utf16")

_UNI_TO_ASCII = {
    "✅": "[OK]", "❌": "[X]", "⚠": "[!]", "⏳": "[..]", "📊": "[#]",
    "🔍": "[?]", "✔": "[v]", "ℹ️": "[i]", "›": ">", "»": ">>",
    "─": "-", "═": "=", "║": "|", "╔": "+", "╗": "+", "╚": "+", "╝": "+",
    "⠋": "|", "⠙": "/", "⠹": "-", "⠸": "\\", "⠼": "|",
    "⠴": "/", "⠦": "-", "⠧": "\\", "⠇": "|", "⠏": "/",
    "…": "...",
}

def _safe(text: str) -> str:
    """Return text with Unicode glyphs replaced by ASCII when needed."""
    if _UTF8_OK:
        return text
    for uni, asc in _UNI_TO_ASCII.items():
        text = text.replace(uni, asc)
    return text

                                                                             
_real_print = print
def print(*args, **kwargs):
    _real_print(*[_safe(str(a)) for a in args], **kwargs)

                                                                                
BASE_URL     = "https://web.iitm.ac.in/bioinfo2/cpad2"
KINETICS_URL = f"{BASE_URL}/kinetics/"
DOWNLOAD_URL = f"{BASE_URL}/downloadentry/{{eid}}/csv/"
                                                                  

DOWNLOAD_DIR = Path("CSV Data Files")
DEBUG_DIR    = Path("debug")

                  
TIMEOUT_EL          = 40
DL_DELAY            = 0.7
RESULT_WAIT_TIMEOUT = 90
JS_READY_EXTRA_WAIT = 1.5
PAGE_NEXT_WAIT      = 45

              
DL_MAX_RETRIES   = 6
DL_RETRY_BACKOFF = 2
PROBE_MAX_TRIES  = 8
HTTP_RETRY_TOTAL = 6
HTTP_BACKOFF     = 1.5

                                                                           
_ID_RE = re.compile(r"\b[RTO]-\d{4,6}\b")

                                                                                
DATASETS = {
    "1": "Aggregation Rates (kagg)",
    "2": "Intensity: Time-dependent aggregation experiments",
    "3": "Intensity: Other aggregation experiments",
}
                                                   
                                                       
_DS_PROT_SEL_IDX = {"1": 1, "2": 0, "3": 2}


_ENTRY_ID_STRICT_RE = re.compile(r"^([RTO])-(\d{4,6})$")

# Thread-safe set of 404 IDs accumulated during download_all
_404_IDS: set  = set()
_404_LOCK       = threading.Lock()

                                  
_ID_TYPE_LABELS = {
    "R": "Aggregation Rates (kagg)",
    "T": "Time-dependent aggregation (intensity vs time)",
    "O": "Other aggregation experiments (intensity-based)",
}

                                                   
_PREFIX_TO_DS_KEY = {
    "R": "1",
    "T": "2",
    "O": "3",
}

                                                          
_DS_KEY_TO_PREFIX = {v: k for k, v in _PREFIX_TO_DS_KEY.items()}


class EntryIDError(ValueError):
    """Raised when an entry ID does not conform to the [R|T|O]-XXXX format."""


def classify_entry_id(eid: str) -> dict:
    """
    Validate and classify a single entry ID string.

    Parameters
    ----------
    eid : str
        A raw entry ID such as 'T-0042', 'R-0010', 'O-0003'.

    Returns
    -------
    dict with keys:
        - 'id'       : str  — the original ID
        - 'prefix'   : str  — 'R', 'T', or 'O'
        - 'number'   : str  — zero-padded digit suffix
        - 'type'     : str  — human-readable category label
        - 'ds_key'   : str  — corresponding DATASETS key ('1', '2', or '3')
        - 'is_kagg'  : bool — True only for R- IDs
        - 'is_time'  : bool — True only for T- IDs
        - 'is_other' : bool — True only for O- IDs

    Raises
    ------
    EntryIDError
        If the ID does not match the expected format [R|T|O]-XXXX.
    """
    m = _ENTRY_ID_STRICT_RE.match(eid.strip())
    if not m:
        raise EntryIDError(
            f"Invalid entry ID format: {eid!r}. "
            f"Expected format: [R|T|O]-XXXX (e.g. 'T-0042', 'R-0010', 'O-0003')."
        )
    prefix, number = m.group(1), m.group(2)
    return {
        "id":       eid,
        "prefix":   prefix,
        "number":   number,
        "type":     _ID_TYPE_LABELS[prefix],
        "ds_key":   _PREFIX_TO_DS_KEY[prefix],
        "is_kagg":  prefix == "R",
        "is_time":  prefix == "T",
        "is_other": prefix == "O",
    }


def classify_entry_ids(eids: list) -> dict:
    """
    Classify and partition a list of entry IDs by type.

    Parameters
    ----------
    eids : list of str

    Returns
    -------
    dict with keys:
        - 'kagg'    : list[str] — R- IDs (Aggregation Rates)
        - 'time'    : list[str] — T- IDs (Time-dependent)
        - 'other'   : list[str] — O- IDs (Other experiments)
        - 'invalid' : list[str] — IDs that failed validation (never raises)
        - 'by_id'   : dict[str, dict] — full classify_entry_id result per valid ID
    """
    result: dict = {"kagg": [], "time": [], "other": [], "invalid": [], "by_id": {}}
    for eid in eids:
        try:
            info = classify_entry_id(eid)
            result["by_id"][eid] = info
            if info["is_kagg"]:
                result["kagg"].append(eid)
            elif info["is_time"]:
                result["time"].append(eid)
            else:
                result["other"].append(eid)
        except EntryIDError:
            result["invalid"].append(eid)
    return result


def assert_id_type(eid: str, expected_prefix: str) -> None:
    """
    Assert that a specific entry ID belongs to the expected type.

    Parameters
    ----------
    eid             : str — e.g. 'T-0042'
    expected_prefix : str — one of 'R', 'T', 'O'

    Raises
    ------
    EntryIDError
        If the ID is invalid or does not match the expected prefix.
    """
    info = classify_entry_id(eid)
    if info["prefix"] != expected_prefix:
        raise EntryIDError(
            f"ID {eid!r} is type '{info['prefix']}' ({info['type']}), "
            f"but expected type '{expected_prefix}' "
            f"({_ID_TYPE_LABELS[expected_prefix]})."
        )


MUTATIONS = ["Wild type", "Single", "Double", "Triple", "Multiple", "Modified"]
MUTATION_LABELS = [
    "Wild Type", "Single Mutation", "Double Mutation",
    "Triple Mutation", "Multiple Mutations (> 3)", "Chemical Modification",
]
_MUT_CB = {
    "Wild type": "mut_cl_wt",   "Single":   "mut_cl_single",
    "Double":    "mut_cl_double","Triple":   "mut_cl_triple",
    "Multiple":  "mut_cl_multi","Modified": "mut_cl_modified",
}
_ALL_MUT_CBS  = list(_MUT_CB.values())
METHODS = [
    "ThT (Thioflavin-T)", "Congo Red", "ThS (Thioflavin-S)",
    "Turbidity", "Cytofluor II",
]
_METH_CB = {
    "ThT (Thioflavin-T)":  "exp_tflavinT",
    "Congo Red":           "exp_congo",
    "ThS (Thioflavin-S)": "exp_tflavinS",
    "Turbidity":           "exp_turbidity",
    "Cytofluor II":        "exp_cytoflo",
}
_ALL_METH_CBS = list(_METH_CB.values())
_MEAS_CBS     = ["mesr_fluor", "mesr_light", "mesr_immuno"]
_SKIP_OPTS    = frozenset(["", ".", "-", "all", "all proteins",
                            "--select--", "select protein"])


class Spinner:
    _F = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
    def __init__(self, msg):
        self._msg, self._stop = msg, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
    def _run(self):
        for f in itertools.cycle(self._F):
            if self._stop.is_set(): break
            print(f"\r  {f}  {self._msg}", end="", flush=True)
            time.sleep(0.08)
    def __enter__(self): self._t.start(); return self
    def __exit__(self, *_):
        self._stop.set(); self._t.join()
        print(f"\r  ✅  {self._msg}                    ")

def _inp(prompt):
    try:    return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\n  Goodbye.\n"); sys.exit(0)

def _banner(t):
    w = max(len(t) + 4, 52)
    print(f"\n  ╔{'═'*w}╗\n  ║  {t:<{w-2}}║\n  ╚{'═'*w}╝\n")

def _rule(lbl=""):
    if lbl: print(f"\n  ── {lbl} {'─'*max(2,50-len(lbl))}")
    else:   print(f"  {'─'*54}")

def _save_debug(driver, tag="debug"):
    DEBUG_DIR.mkdir(exist_ok=True)
    ts = int(time.time())
    hp = DEBUG_DIR / f"{tag}_{ts}.html"
    pp = DEBUG_DIR / f"{tag}_{ts}.png"
    try:
        hp.write_text(driver.page_source, "utf-8")
        driver.save_screenshot(str(pp))
        print(f"  🔍  Debug saved -> {hp}  +  {pp}")
    except Exception as e:
        print(f"  ⚠  Debug save failed: {e}")


def _make_driver(headless=True):
    opts = ChromeOptions()
    if headless:
        opts.add_argument("--headless=new")
    for arg in ["--no-sandbox","--disable-dev-shm-usage","--disable-gpu",
                "--window-size=1440,900","--disable-blink-features=AutomationControlled"]:
        opts.add_argument(arg)
    opts.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
    opts.add_experimental_option("excludeSwitches", ["enable-logging","enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)
    try:
        drv = (webdriver.Chrome(
                   service=ChromeService(ChromeDriverManager().install()), options=opts)
               if _wdm else webdriver.Chrome(options=opts))
        drv.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument",
            {"source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"})
        return drv
    except WebDriverException as e:
        sys.exit(f"\n  ❌  Could not launch Chrome: {e}\n"
                 "     Install Chrome and: pip install webdriver-manager\n")


def _wait_js(driver, extra=JS_READY_EXTRA_WAIT):
    try:
        WebDriverWait(driver, 15).until(
            lambda d: d.execute_script("return document.readyState") == "complete")
    except Exception: pass
    time.sleep(extra)

def _safe_click(driver, el):
    try: el.click()
    except Exception:
        try: driver.execute_script("arguments[0].click();", el)
        except Exception: pass

def _tick(driver, name):
    try:
        cb = driver.find_element(By.NAME, name)
        if not cb.is_selected(): _safe_click(driver, cb)
        return True
    except NoSuchElementException: return False

def _untick_all(driver, names):
    for n in names:
        try:
            cb = driver.find_element(By.NAME, n)
            if cb.is_selected(): _safe_click(driver, cb)
        except NoSuchElementException: pass

def _tick_by_label(driver, text):
    try:
        for lbl in driver.find_elements(By.TAG_NAME, "label"):
            if text.lower() in lbl.text.lower():
                fid = lbl.get_attribute("for")
                if fid:
                    try:
                        cb = driver.find_element(By.ID, fid)
                        if not cb.is_selected(): _safe_click(driver, cb)
                        return True
                    except NoSuchElementException: pass
                try:
                    cb = lbl.find_element(By.TAG_NAME, "input")
                    if not cb.is_selected(): _safe_click(driver, cb)
                    return True
                except NoSuchElementException: pass
    except Exception: pass
    return False


def _get_protein_selects_js(driver):
    raw = driver.execute_script("""
        const skip = new Set(['','all','all proteins','--select--','select protein','.','-']);
        const result = [];
        document.querySelectorAll('select').forEach(sel => {
            const opts = [];
            for (const o of sel.options) {
                const t = o.text.trim();
                if (t && !skip.has(t.toLowerCase())) opts.push({text:t, value:o.value});
            }
            if (opts.length >= 5) result.push({name: sel.name||sel.id||'', opts});
        });
        return JSON.stringify(result);
    """)
    try: return json.loads(raw) if raw else []
    except Exception: return []

def load_proteins_for_dataset(driver, ds_key):
    """Returns (text_list, opts_list_with_values)"""
    prot_selects = _get_protein_selects_js(driver)
    if not prot_selects:
        return [], []

    if ds_key is None:
        seen, merged = set(), []
        for entry in prot_selects:
            for item in entry["opts"]:
                if item["text"] not in seen:
                    merged.append(item); seen.add(item["text"])
        return [i["text"] for i in merged], merged

    sel_idx = _DS_PROT_SEL_IDX.get(ds_key)
    if sel_idx is not None and sel_idx < len(prot_selects):
        entry = prot_selects[sel_idx]
        return [i["text"] for i in entry["opts"]], entry["opts"]

    for entry in prot_selects:
        if entry["opts"]:
            return [i["text"] for i in entry["opts"]], entry["opts"]
    return [], []


def ask_dataset():
    _banner("Step 1 — Choose a Dataset")
    for k, lbl in DATASETS.items():
        print(f"  {k}.  {lbl}")
    n = len(DATASETS) + 1
    print(f"  {n}.  All datasets\n")
    while True:
        c = _inp(f"  Choice [1-{n}]: ")
        if c == str(n): print("  ✔  All datasets\n"); return None
        if c in DATASETS: print(f"  ✔  {DATASETS[c]}\n"); return c
        print(f"  ⚠  Please enter a number between 1 and {n}\n")


def ask_protein(proteins, prot_opts):
    _banner("Step 2 — Specify a Protein")
    if not proteins:
        print("  ⚠  Protein list unavailable — using All proteins.\n")
        print("  ✔  All proteins\n"); return None

                                                               
    for i, p in enumerate(proteins, 1):
        print(f"  {i:>3}.  {p}")
    n = len(proteins) + 1
    print(f"  {n:>3}.  All proteins\n")

    while True:
        raw = _inp(f"  Choice [1-{n}]: ")
        try: c = int(raw)
        except ValueError: print("  ⚠  Please enter a number.\n"); continue
        if c == n:   print("  ✔  All proteins\n"); return None
        if 1 <= c <= len(proteins):
            chosen = proteins[c-1]
            val    = prot_opts[c-1]["value"] if prot_opts else chosen
            print(f"  ✔  {chosen}\n"); return chosen, val
        print(f"  ⚠  Please enter a number between 1 and {n}\n")


def ask_mutation():
    _banner("Step 3 — Choose Mutation Type")
    for i, lbl in enumerate(MUTATION_LABELS, 1):
        print(f"  {i}.  {lbl}")
    n = len(MUTATION_LABELS) + 1
    print(f"  {n}.  All mutation types\n")
    while True:
        raw = _inp(f"  Choice [1-{n}]: ")
        try: c = int(raw)
        except ValueError: print("  ⚠  Please enter a number.\n"); continue
        if c == n: print("  ✔  All mutation types\n"); return None
        if 1 <= c <= len(MUTATIONS):
            print(f"  ✔  {MUTATION_LABELS[c-1]}\n"); return MUTATIONS[c-1]
        print(f"  ⚠  Please enter a number between 1 and {n}\n")


def ask_method():
    _banner("Step 4 — Choose Experimental Method")
    for i, m in enumerate(METHODS, 1):
        print(f"  {i}.  {m}")
    n = len(METHODS) + 1
    print(f"  {n}.  All methods\n")
    while True:
        raw = _inp(f"  Choice [1-{n}]: ")
        try: c = int(raw)
        except ValueError: print("  ⚠  Please enter a number.\n"); continue
        if c == n: print("  ✔  All methods\n"); return None
        if 1 <= c <= len(METHODS):
            print(f"  ✔  {METHODS[c-1]}\n"); return METHODS[c-1]
        print(f"  ⚠  Please enter a number between 1 and {n}\n")


def _extract_ids(html, driver=None):
    """Return a set of full ID strings like 'T-0042', 'R-0010', 'O-0003'."""
    ids = set()

    soup = BeautifulSoup(html, "html.parser")

                                           
    for a in soup.find_all("a", href=True):
        ids |= set(_ID_RE.findall(a["href"]))
        ids |= set(_ID_RE.findall(a.get_text()))

                                 
    for td in soup.find_all("td"):
        ids |= set(_ID_RE.findall(td.get_text()))

                                                           
    for el in soup.find_all(True):
        for val in el.attrs.values():
            if isinstance(val, str):
                ids |= set(_ID_RE.findall(val))

                                                                          
    ids |= set(_ID_RE.findall(html))

                                                                           
    if driver and not ids:
        try:
            raw = driver.execute_script(r"""
                const pat = /\b[RTO]-\d{4,6}\b/g;
                const ids = new Set();
                document.querySelectorAll('a[href],td,[data-entry]').forEach(el => {
                    (el.href   || '').match(pat)?.forEach(x => ids.add(x));
                    (el.textContent || '').match(pat)?.forEach(x => ids.add(x));
                    Object.values(el.dataset||{}).forEach(v =>
                        (v||'').match(pat)?.forEach(x => ids.add(x)));
                });
                // Also scan all text nodes
                const walker = document.createTreeWalker(
                    document.body, NodeFilter.SHOW_TEXT);
                let node;
                while (node = walker.nextNode()) {
                    (node.textContent||'').match(pat)?.forEach(x => ids.add(x));
                }
                return JSON.stringify([...ids]);
            """)
            if raw:
                ids |= set(json.loads(raw))
        except Exception:
            pass

    return ids


def _wait_for_results(driver, timeout=RESULT_WAIT_TIMEOUT):
    """
    Poll until either:
    (a) A valid entry ID appears in the page source, OR
    (b) A 'no results' / 'no records' message appears.
    Scrolls periodically to trigger lazy rendering.
    """
    print("  ⏳  Waiting for results table to render...")
    end = time.time() + timeout
    attempt = 0
    while time.time() < end:
        attempt += 1
        src = driver.page_source

                             
        if _ID_RE.search(src):
            print(f"  ✅  Results detected after ~{attempt*2}s")
            return src

                                               
        low = src.lower()
        if any(k in low for k in ("no records found","no results found",
                                   "no data found","no entries found",
                                   "no matching","0 results")):
            print("  ℹ️   Server returned: no matching records.")
            return src

                                                              
        try:
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        except Exception:
            pass
        time.sleep(2)

    print(f"  ⚠  Timeout after {timeout}s — returning page source as-is.")
    return driver.page_source


def _page_has_no_results(html):
    low = html.lower()
    return any(p in low for p in (
        "no records found","no results found","no data found",
        "no entries found","no matching","0 results",
    ))


def _set_dataset(driver, ds_key):
    """Pick the dataset <select> whose options match DATASETS[ds_key]."""
    if not ds_key:
        return
    ds_text = DATASETS[ds_key]
    set_ok = False
    try:
        for el in driver.find_elements(By.TAG_NAME, "select"):
            try:
                sel = Select(el)
                for opt in sel.options:
                    if (ds_text.lower() in opt.text.lower() or
                            opt.text.lower() in ds_text.lower()):
                        sel.select_by_visible_text(opt.text)
                        set_ok = True
                        break
                if set_ok:
                    break
            except Exception:
                continue
    except Exception as e:
        print(f"  ⚠  Dataset select error: {e}")
    if not set_ok:
        print(f"  ⚠  Could not set dataset '{ds_text}' — using default (Time-dependent).")
    time.sleep(0.8)


def _set_protein(driver, ds_key, protein_info):
    """Use a JS positional approach to set the protein <select> element.
    Matches by option value first (most reliable), then by visible text."""
    if not protein_info:
        return
    protein_name, protein_val = protein_info
    sel_idx = _DS_PROT_SEL_IDX.get(ds_key, 0) if ds_key else 0
    try:
        driver.execute_script(f"""
            const skip = new Set(['','all','all proteins','--select--','select protein','.','-']);
            const protSelects = [];
            document.querySelectorAll('select').forEach(sel => {{
                const count = [...sel.options].filter(
                    o => o.text.trim() && !skip.has(o.text.trim().toLowerCase())
                ).length;
                if (count >= 5) protSelects.push(sel);
            }});
            const target = protSelects[{sel_idx}];
            if (target) {{
                const val  = {json.dumps(protein_val)};
                const name = {json.dumps(protein_name.lower())};
                let done   = false;
                for (const o of target.options) {{
                    if (o.value === val) {{
                        target.value = o.value;
                        target.dispatchEvent(new Event('change', {{bubbles:true}}));
                        done = true; break;
                    }}
                }}
                if (!done) {{
                    for (const o of target.options) {{
                        if (o.text.trim().toLowerCase().includes(name)) {{
                            target.value = o.value;
                            target.dispatchEvent(new Event('change', {{bubbles:true}}));
                            break;
                        }}
                    }}
                }}
            }}
        """)
    except Exception as e:
        print(f"  ⚠  Protein JS select failed: {e}")
    time.sleep(0.4)


def _set_checkbox_group(driver, selection, lookup_dict, all_names):
    """Tick exactly `selection` (or all if None). Falls back to label match."""
    if selection:
        _untick_all(driver, all_names)
        if not _tick(driver, lookup_dict.get(selection, "")):
            _tick_by_label(driver, selection)
    else:
        for cb in all_names:
            _tick(driver, cb)


def _click_submit(driver):
    """Try every plausible submit-button selector; fall back to JS form.submit()."""
    for css in ("input[type='submit']", "button[type='submit']",
                "input[value*='Submit']", "input[value*='Search']", "button.submit"):
        try:
            btn = driver.find_element(By.CSS_SELECTOR, css)
            _safe_click(driver, btn)
            return True
        except NoSuchElementException:
            pass
    try:
        driver.execute_script("document.querySelector('form').submit();")
        return True
    except Exception:
        return False


def fill_and_submit(driver, ds_key, protein_info, mutation, method):
    """Load the form, set every field, submit, wait for the results table.

    protein_info: None, OR (protein_name_str, option_value_str)
    Returns the rendered HTML on success, or None on any failure.
    """
    print("  Loading form...")
    driver.get(KINETICS_URL)

    try:
        WebDriverWait(driver, TIMEOUT_EL).until(
            EC.presence_of_element_located(
                (By.CSS_SELECTOR, "input[type='submit'],button[type='submit']")))
    except TimeoutException:
        print("  ❌  Form did not load within timeout.")
        _save_debug(driver, "form_load_fail")
        return None
    _wait_js(driver, extra=2.0)

    _set_dataset(driver, ds_key)
    _set_protein(driver, ds_key, protein_info)
    for cb in _MEAS_CBS:
        _tick(driver, cb)
    _set_checkbox_group(driver, mutation, _MUT_CB,  _ALL_MUT_CBS)
    _set_checkbox_group(driver, method,   _METH_CB, _ALL_METH_CBS)

                                       
    try:
        cb = driver.find_element(By.NAME, "col_default")
        if not cb.is_selected():
            _safe_click(driver, cb)
    except NoSuchElementException:
        pass

    print("  Submitting form (POST + CSRF) via Selenium...")
    if not _click_submit(driver):
        print("  ❌  No submit button found.")
        _save_debug(driver, "no_submit")
        return None

                                                               
    _wait_js(driver, extra=1.0)
    return _wait_for_results(driver, timeout=RESULT_WAIT_TIMEOUT)


def _probe_for_ids(driver, html, max_retries=5):
    """
    If initial extraction found nothing, try harder:
    - Re-scroll the page multiple times
    - Wait up to max_retries * 5 seconds more
    - Read page source fresh each time
    """
    ids = _extract_ids(html, driver)
    if ids:
        return ids, html

    print("  ⚠  IDs not in initial HTML — probing DOM with retries...")
    for attempt in range(1, max_retries + 1):
        try:
                                    
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(3)
            driver.execute_script("window.scrollTo(0, 0);")
            time.sleep(1)
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(2)
        except Exception:
            pass

        fresh_html = driver.page_source
        ids = _extract_ids(fresh_html, driver)
        if ids:
            print(f"  ✅  Found {len(ids)} IDs on probe attempt {attempt}.")
            return ids, fresh_html

        print(f"  ⚠  Probe {attempt}/{max_retries} — still no IDs. Waiting 5s...")
        time.sleep(5)

    return set(), html


def _total_pages(html):
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ")

    m = re.search(r"[Pp]age\s+\d+\s+of\s+(\d+)", text)
    if m: return int(m.group(1))

    m = re.search(r"of\s+([\d,]+)\s+(?:entr|record|result)", text, re.I)
    if m: return max(1, (int(m.group(1).replace(",","")) + 29) // 30)

    m = re.search(r"(\d+)\s+(?:result|record|entr)", text, re.I)
    if m:
        cnt = int(m.group(1))
        if cnt > 0: return max(1, (cnt + 29) // 30)

                                                                         
    maxp = 1
    for a in soup.find_all("a", href=True):
        txt = a.get_text(strip=True)
        if re.fullmatch(r"\d{1,4}", txt):
            if (re.search(r"[?&]page=\d+", a["href"]) or
                    re.search(r"/page/\d+", a["href"])):
                candidate = int(txt)
                if candidate <= 9999:
                    maxp = max(maxp, candidate)
    return maxp


def _click_next(driver):
    for css in ("a[rel='next']","li.next>a","a.next",
                "a[aria-label='Next']","a[title='Next']"):
        try:
            btn = driver.find_element(By.CSS_SELECTOR, css)
            if btn.is_displayed() and btn.is_enabled():
                _safe_click(driver, btn); return True
        except (NoSuchElementException, StaleElementReferenceException): pass
    try:
        for a in driver.find_elements(By.TAG_NAME, "a"):
            if a.get_attribute("textContent").strip().lower() in\
                    ("next","›","»",">","next »","next ›"):
                if a.is_displayed() and a.is_enabled():
                    _safe_click(driver, a); return True
    except Exception: pass
    return False


def crawl_all_pages(driver, html_page1):
    all_ids      = _extract_ids(html_page1, driver)
    total_pg     = _total_pages(html_page1)
    page         = 1
    empty_streak = 0

    print(f"  ✅  Page 1/{total_pg}  →  {len(all_ids)} entries")

    if total_pg <= 1 and len(all_ids) < 30:
        return sorted(all_ids)

    while True:
        if not _click_next(driver): break
        page += 1
        _wait_js(driver, extra=0.5)
        html = _wait_for_results(driver, timeout=PAGE_NEXT_WAIT)
        if not html:
            empty_streak += 1
            if empty_streak >= 3: break
            continue

        new = _extract_ids(html, driver) - all_ids
        if not new:
            empty_streak += 1
            print(f"\r  ⚠   Page {page}/{total_pg}  — no new IDs (streak {empty_streak}/3)")
            if empty_streak >= 3: break
            continue

        empty_streak = 0
        all_ids |= new
        print(f"\r  ✅  Page {page}/{total_pg}  +{len(new)} new  (total {len(all_ids)})")

    print(f"\n  ✅  Crawl done — {len(all_ids)} unique entry IDs.")
    return sorted(all_ids)


def _valid_csv(text):
    if not text: return False
    t = text.lstrip("\ufeff").strip()
    if not t or t.startswith("<") or "<html" in t[:300].lower(): return False
    if "not found" in t[:200].lower(): return False
    try:
        rows = [r for r in csv.reader(io.StringIO(t)) if any(c.strip() for c in r)]
    except Exception: return False
    if len(rows) < 2: return False
    hdr = {c.strip().strip('"').lower() for c in rows[0]}
    return "entry" in hdr or len(hdr) >= 3


def _make_session(driver=None):
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=HTTP_RETRY_TOTAL, backoff_factor=HTTP_BACKOFF,
        status_forcelist=[429,500,502,503,504], allowed_methods=["GET"],
        connect=HTTP_RETRY_TOTAL, read=HTTP_RETRY_TOTAL,  # retry on network timeout
    )))
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "Accept":     "text/html,*/*;q=0.9",
        "Referer":    KINETICS_URL,
    })
    if driver:
        for ck in driver.get_cookies():
            s.cookies.set(ck["name"], ck["value"], domain=ck.get("domain",""))
    return s


def _make_worker_session(base_sess):
    """Create an independent requests.Session for a parallel download worker.
    Copies retry config and cookies from base_sess so authentication carries over."""
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=HTTP_RETRY_TOTAL, backoff_factor=HTTP_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"],
        connect=HTTP_RETRY_TOTAL, read=HTTP_RETRY_TOTAL,
    )))
    s.headers.update(base_sess.headers)
    for c in base_sess.cookies:
        s.cookies.set(c.name, c.value, domain=getattr(c, "domain", ""))
    return s


def _dl_one(sess, eid):
    """Download one entry CSV with retry on network timeout or server error."""
    url = DOWNLOAD_URL.format(eid=eid)
    for attempt in range(DL_MAX_RETRIES):
        wait = DL_RETRY_BACKOFF ** attempt
        try:
            r = sess.get(url, timeout=(10, 60), headers={"Referer": KINETICS_URL})
            if r.status_code == 200:
                text = r.text.strip()
                if _valid_csv(text): return text
                soup = BeautifulSoup(r.text, "html.parser")
                for tag in soup.find_all(["pre","code","textarea"]):
                    t = tag.get_text()
                    if _valid_csv(t): return t.strip()
            elif r.status_code == 404:
                with _404_LOCK:
                    _404_IDS.add(eid)
                print(f"\n  ⚠  404 for {eid} — skipping.")
                return None
            else:
                print(f"\n  ⚠  HTTP {r.status_code} for {eid} (attempt {attempt+1}/{DL_MAX_RETRIES})")
        except requests.exceptions.ConnectTimeout as e:
            print(f"\n  ⚠  Connect timeout for {eid} (attempt {attempt+1}/{DL_MAX_RETRIES}) — retry in {wait:.0f}s")
        except requests.exceptions.ReadTimeout as e:
            print(f"\n  ⚠  Read timeout for {eid} (attempt {attempt+1}/{DL_MAX_RETRIES}) — retry in {wait:.0f}s")
        except requests.exceptions.ConnectionError as e:
            print(f"\n  ⚠  Connection error for {eid} (attempt {attempt+1}/{DL_MAX_RETRIES}) — retry in {wait:.0f}s")
        except Exception as e:
            print(f"\n  ⚠  Download error attempt {attempt+1}: {e}")
        if attempt < DL_MAX_RETRIES - 1:
            time.sleep(wait)
    return None


def download_all(sess, entry_ids, force=False, n_workers=3):
    """Download entry CSVs with optional parallelism, tqdm progress, and manifest.

    Parameters
    ----------
    force     : re-download even when a valid file already exists
    n_workers : parallel download threads (default 3; use 1 to disable)
    """
    from concurrent.futures import ThreadPoolExecutor

    DOWNLOAD_DIR.mkdir(exist_ok=True)
    total  = len(entry_ids)
    saved  = []
    cached = []
    failed = []
    lock   = threading.Lock()

    # Optional tqdm progress bar (already in requirements.txt)
    try:
        from tqdm import tqdm
        pbar = tqdm(total=total, unit="file", ncols=80, desc="Downloading")
    except ImportError:
        pbar = None

    def _process(eid):
        dest = DOWNLOAD_DIR / f"{eid}.csv"
        worker_sess = _make_worker_session(sess)

        # Skip if a valid file already exists (unless --force)
        if not force and dest.exists():
            try:
                if _valid_csv(dest.read_text("utf-8")):
                    with lock:
                        saved.append(dest)
                        cached.append(eid)
                    if pbar: pbar.update(1)
                    return
                dest.unlink()
            except Exception:
                pass

        time.sleep(DL_DELAY)
        text = _dl_one(worker_sess, eid)
        with lock:
            if text:
                dest.write_text(text, "utf-8")
                saved.append(dest)
            else:
                failed.append(eid)
        if pbar: pbar.update(1)

    print()
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_process, entry_ids))
    else:
        for eid in entry_ids:
            _process(eid)

    if pbar:
        pbar.close()

    new_ct = len(saved) - len(cached)
    print(f"  ✅  {len(saved)}/{total} files  "
          f"({new_ct} new, {len(cached)} cached, {len(failed)} failed)   ")

    # Write download manifest (JSON)
    manifest = {
        "total": total,
        "saved": len(saved),
        "cached": len(cached),
        "new_downloads": new_ct,
        "failed": sorted(failed),
        "missing_404": sorted(_404_IDS),
        "timestamp": int(time.time()),
    }
    manifest_path = DOWNLOAD_DIR / "download_log.json"
    try:
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"  📊  Manifest → {manifest_path}")
    except Exception as e:
        print(f"  ⚠  Manifest write failed: {e}")

    # Write missing IDs file (separate from main log)
    if _404_IDS:
        missing_path = DOWNLOAD_DIR / "missing_ids.txt"
        try:
            missing_path.write_text("\n".join(sorted(_404_IDS)) + "\n")
            print(f"  ⚠  {len(_404_IDS)} missing IDs → {missing_path}")
        except Exception as e:
            print(f"  ⚠  Missing IDs write failed: {e}")

    return sorted(saved)


def main(force=False, workers=3):
    print("\n  ╔════════════════════════════════════════════════╗")
    print("  ║   CPAD 2.0 — Aggregation Kinetics Downloader   ║")
    print("  ╚════════════════════════════════════════════════╝")
    ds_key = ask_dataset()

    print("  Launching headless Chrome...")
    driver = _make_driver(headless=True)
    print("  Loading CPAD 2.0 kinetics page...")
    driver.get(KINETICS_URL)
    _wait_js(driver, extra=3)

    ds_label = DATASETS.get(ds_key, "All datasets")
    print(f"  Reading protein list for: {ds_label}...")
    proteins, prot_opts = load_proteins_for_dataset(driver, ds_key)
    if not proteins:
        print("  ⚠  Dropdowns empty — retrying in 5 s...")
        time.sleep(5)
        driver.refresh()
        _wait_js(driver, extra=3)
        proteins, prot_opts = load_proteins_for_dataset(driver, ds_key)

    print(f"  ✅  {len(proteins)} proteins loaded.\n" if proteins
          else "  ⚠  No proteins — defaulting to All.\n")

    protein_sel = ask_protein(proteins, prot_opts)
    mutation    = ask_mutation()
    method      = ask_method()

    _rule("Your Selections")
    print(f"  Dataset  : {ds_label}")
    print(f"  Protein  : {protein_sel[0] if protein_sel else 'All proteins'}")
    mut_label = (MUTATION_LABELS[MUTATIONS.index(mutation)]
                 if mutation else "All mutation types")
    print(f"  Mutation : {mut_label}")
    print(f"  Method   : {method or 'All methods'}")
    _rule()

    if _inp("  Proceed? [Y/n]: ").lower() == "n":
        print("  Aborted.\n"); driver.quit(); sys.exit(0)

                                                                                 
    html1 = fill_and_submit(driver, ds_key, protein_sel, mutation, method)

    if html1 is None:
        _save_debug(driver, "submit_fail")
        print("\n  ❌  Form submission failed.\n")
        driver.quit(); sys.exit(1)

    if _page_has_no_results(html1):
        print("\n  ❌  No matching entries found.")
        print("     Try 'All proteins' or 'All methods' to broaden the search.\n")
        _save_debug(driver, "no_results")
        driver.quit(); sys.exit(1)

                                                                                 
    ids_found, html1 = _probe_for_ids(driver, html1, max_retries=PROBE_MAX_TRIES)

    if not ids_found:
        print("\n  ❌  Entry IDs not found after all retries.")
        _save_debug(driver, "no_ids")
        print("     Open debug/no_ids_*.html in a browser to inspect the actual DOM.")
        print("     Also confirm the form is submitting correctly in the screenshot.\n")
        driver.quit(); sys.exit(1)

                                                                                 
    entry_ids = crawl_all_pages(driver, html1)
    if not entry_ids:
        print("\n  ❌  No entry IDs collected.\n")
        _save_debug(driver, "empty_crawl")
        driver.quit(); sys.exit(1)

    print(f"\n  ✅  {len(entry_ids)} entries found before classification.\n")

                                                                                
    classified = classify_entry_ids(entry_ids)

    if classified["invalid"]:
        sample = classified["invalid"][:5]
        ellipsis = "…" if len(classified["invalid"]) > 5 else ""
        print(f"  ⚠  {len(classified['invalid'])} unrecognised ID(s) skipped: "
              f"{sample}{ellipsis}")

    print(f"  📊  ID breakdown —  "
          f"R- (kagg): {len(classified['kagg'])}   "
          f"T- (time): {len(classified['time'])}   "
          f"O- (other): {len(classified['other'])}")

                                                                        
    if ds_key is not None:
        expected_prefix = _DS_KEY_TO_PREFIX[ds_key]
        bucket_map      = {"R": "kagg", "T": "time", "O": "other"}
        bucket          = bucket_map[expected_prefix]
        filtered_ids    = classified[bucket]
        dropped         = len(entry_ids) - len(filtered_ids)

        if dropped:
            print(f"  ⚠  Dropped {dropped} ID(s) whose prefix does not match "
                  f"dataset '{ds_label}' (expected prefix: {expected_prefix}-).")

        entry_ids = filtered_ids
    else:
                                                                       
        entry_ids = classified["kagg"] + classified["time"] + classified["other"]

    if not entry_ids:
        print("\n  ❌  No valid entry IDs remain after type filtering.\n")
        driver.quit(); sys.exit(1)

    print(f"\n  ✅  {len(entry_ids)} entries to download.\n")

    sess = _make_session(driver)
    driver.quit()


    saved = download_all(sess, entry_ids, force=force, n_workers=workers)
    if not saved:
        print("\n  ❌  No CSV files could be downloaded.\n"); sys.exit(1)

    print(f"\n  ✅  Done — {len(saved)} CSVs saved to:")
    print(f"     {DOWNLOAD_DIR.resolve()}/\n")


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser(add_help=False)
    _p.add_argument("--self-test", action="store_true")
    _p.add_argument("--force",   action="store_true",
                    help="re-download even when file already exists and is valid")
    _p.add_argument("--workers", type=int, default=3,
                    help="parallel download threads (default 3; 1 = serial)")
    _cli, _ = _p.parse_known_args()

    if _cli.self_test:
        import unittest

        class TestEntryIDClassification(unittest.TestCase):
            def test_valid_T(self):
                info = classify_entry_id("T-0042")
                self.assertEqual(info["prefix"], "T")
                self.assertEqual(info["number"], "0042")
                self.assertTrue(info["is_time"])
                self.assertEqual(info["ds_key"], "2")

            def test_valid_R(self):
                info = classify_entry_id("R-0010")
                self.assertEqual(info["prefix"], "R")
                self.assertTrue(info["is_kagg"])
                self.assertEqual(info["ds_key"], "1")

            def test_valid_O(self):
                info = classify_entry_id("O-1234")
                self.assertTrue(info["is_other"])
                self.assertEqual(info["ds_key"], "3")

            def test_invalid_format(self):
                for bad in ("X-0042", "T-1", "T-1234567", "0042", "T_0042", ""):
                    with self.assertRaises(EntryIDError, msg=f"should reject {bad!r}"):
                        classify_entry_id(bad)

            def test_assert_id_type_mismatch(self):
                with self.assertRaises(EntryIDError):
                    assert_id_type("R-0010", "T")
                assert_id_type("R-0010", "R")

        class TestBatchClassification(unittest.TestCase):
            def test_partition(self):
                out = classify_entry_ids(["T-0001", "R-0002", "O-0003", "X-bad"])
                self.assertEqual(out["time"],    ["T-0001"])
                self.assertEqual(out["kagg"],    ["R-0002"])
                self.assertEqual(out["other"],   ["O-0003"])
                self.assertEqual(out["invalid"], ["X-bad"])
                self.assertEqual(len(out["by_id"]), 3)

        class TestIDExtractionRegex(unittest.TestCase):
            def test_finds_all_prefixes(self):
                ids = set(_ID_RE.findall(
                    "ref to T-0042 and R-1234, see also O-9876."))
                self.assertEqual(ids, {"T-0042", "R-1234", "O-9876"})

            def test_ignores_invalid(self):
                ids = set(_ID_RE.findall("X-0042 and T-1"))
                self.assertEqual(ids, set())

        class TestCSVValidation(unittest.TestCase):
            def test_valid_csv(self):
                self.assertTrue(_valid_csv("entry,a,b\nT-1,1,2\nT-2,3,4"))

            def test_html_rejected(self):
                self.assertFalse(_valid_csv("<html><body>oops</body></html>"))

            def test_empty_rejected(self):
                self.assertFalse(_valid_csv(""))
                self.assertFalse(_valid_csv("   \n\n  "))

            def test_too_few_rows(self):
                self.assertFalse(_valid_csv("entry,a,b"))

            def test_404_message_rejected(self):
                self.assertFalse(_valid_csv("Not found: entry T-0042"))

        class TestUnicodeFallback(unittest.TestCase):
            def test_safe_returns_text(self):
                out = _safe("Hello [OK]")
                self.assertIn("Hello", out)

        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for cls in (TestEntryIDClassification, TestBatchClassification,
                    TestIDExtractionRegex, TestCSVValidation,
                    TestUnicodeFallback):
            suite.addTests(loader.loadTestsFromTestCase(cls))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    main(force=_cli.force, workers=_cli.workers)
