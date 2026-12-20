"""Streamlit screens for lecturer verification. Any database or email problem stays inside these screens."""
import html
import io
import os
import time

import pandas as pd
import streamlit as st

import verify_core as vc
from verify_core import CLASS_NAMES, CLASSES, STATUS, VerifyError, local_text, total

COLOURS = {"good_weld": "#34D399", "moderate_weld": "#FBBF24", "bad_weld": "#F87171"}
IDLE_SECONDS = 2 * 3600
TROUBLE = "Sistem pengesahan tidak dapat dihubungi sekarang. Penilaian AI dan laporan PDF biasa masih berfungsi. Cuba lagi sebentar lagi."
GUIDE_A = ["Isi nama, kelas dan pilih proses kimpalan.", "Muat naik atau tangkap gambar spesimen kimpalan.",
           "Tekan Run Analysis untuk melihat keputusan AI, skor rubrik awal dan maklum balas.", "Muat turun laporan PDF."]
GUIDE_B = ["Pada halaman keputusan, tekan Hantar untuk Pengesahan Pensyarah.",
           "Isi email anda dua kali, pilih nama pensyarah dan tandakan kotak persetujuan.",
           "Anda akan menerima email pengakuan. Pensyarah akan menyemak dan mengesahkan atau menolak penghantaran anda.",
           "Laporan dan markah muktamad akan dihantar ke email anda. Jika ditolak, ikut arahan dalam email untuk hantar semula."]


@st.cache_resource(show_spinner=False, max_entries=2)
def _build(settings_hash, _cfg, dev):
    return vc.build(_cfg, dev)


def service():
    """The verification service, or None when it is not set up (the rest of the app then works as before)."""
    try:
        cfg = dict(st.secrets["verify"])
    except Exception:
        cfg = {}
    dev = vc.dev_folder() if os.environ.get("AIW_VERIFY_DEV") == "1" else None
    # keyed by the settings, so adding or changing the secrets takes effect without a reboot
    return _build(vc.token_hash(repr(sorted(cfg.items()))), cfg, dev)


def enabled():
    try:
        return service() is not None
    except Exception:
        return False


def guarded(fn, *a, **k):
    """Run a screen; a friendly message instead of a crash when storage or email fails."""
    try:
        return fn(*a, **k)
    except VerifyError as e:
        st.error(str(e), icon=":material/error:")
    except Exception as e:      # st.rerun / st.stop are not Exceptions, so they pass through
        print("verify:", type(e).__name__)
        st.warning(TROUBLE, icon=":material/cloud_off:")


@st.cache_data(show_spinner=False, max_entries=60, ttl=1800)
def photo(name):
    return service().store.get_image(name)


def guide(show_html):
    col = lambda t, items, start: (f'<div class="tile"><b>{t}</b><ol start="{start}" style="margin:8px 0 0;padding-left:22px;color:var(--muted)">'
                                   + "".join(f"<li>{i}</li>" for i in items) + "</ol></div>")
    show_html(f'<div class="hud grid g2">{col("A. Penilaian biasa", GUIDE_A, 1)}{col("B. Pengesahan pensyarah (pilihan)", GUIDE_B, 5)}</div>'
              '<div class="hud note" style="margin-top:10px">Nota: Skor AI ialah penilaian awal. Markah muktamad ditentukan oleh pensyarah.</div>')


# ---------------------------------------------------------------- student
def student_form(result, app_version):
    guarded(_student_form, result, app_version)


def _student_form(result, app_version):
    sent = result.get("submitted")
    if sent:
        st.success(f"Dihantar kepada {sent['lecturer']}. No. rujukan: **{sent['ref']}**. Status: Menunggu Pengesahan.", icon=":material/check_circle:")
        if sent["duplicate"]:
            st.info("Penghantaran ini ditandakan Berulang kerana anda sudah menghantar projek yang sama semester ini.", icon=":material/content_copy:")
        if sent["mailed"]:
            st.caption("Email pengakuan telah dihantar. Jika tiada dalam Inbox, semak folder Spam dan tandakan Not spam.")
        else:
            st.warning("Rekod anda sudah disimpan, tetapi email pengakuan gagal dihantar. Simpan no. rujukan di atas.", icon=":material/mail_off:")
        return
    if not st.session_state.get("verify_open"):
        st.caption("Pilihan: minta pensyarah menyemak keputusan ini dan memberi markah muktamad melalui email.")
        if st.button("Hantar untuk Pengesahan Pensyarah", icon=":material/send:", key="verify_open_btn"):
            st.session_state["verify_open"] = True
            st.rerun()
        return
    v = service()
    people = v.lecturers()
    if not people:
        st.info("Belum ada pensyarah didaftarkan.", icon=":material/info:")
        return
    names = {p["id"]: p["name"] for p in people}
    with st.form("verify_form"):
        a, b = st.columns(2)
        name = a.text_input("Nama", value=result.get("student_name") or "", max_chars=120)
        klass = b.text_input("Kelas", value=result.get("company") or "", max_chars=60)
        email = a.text_input("Email (disyorkan email politeknik)", max_chars=200)
        email2 = b.text_input("Taip semula email", max_chars=200)
        lid = st.selectbox("Pensyarah", list(names), format_func=names.get, index=None, placeholder="Pilih pensyarah")
        ok = st.checkbox("Saya bersetuju nama, kelas, email dan gambar kimpalan saya disimpan serta dilihat oleh pensyarah yang dipilih "
                         "untuk tujuan penilaian (PDPA 2010). Saya boleh meminta data saya dipadam melalui pensyarah.")
        ds = st.checkbox("Pilihan: gambar kimpalan saya (tanpa nama) boleh digunakan untuk melatih dan menguji AI.")
        go = st.form_submit_button("Hantar", type="primary", icon=":material/send:")
    if not go:
        return
    im = result["image"].convert("RGB").copy()
    im.thumbnail((1600, 1600))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)        # a fresh JPEG: phone location data in the original is not kept
    with st.spinner("Menghantar..."):
        row, mailed = v.submit(name=name, klass=klass, email=email, email2=email2, lecturer_id=lid, consent=ok, consent_dataset=ds,
                               image_jpeg=buf.getvalue(), process=result["welding_process"], project=result["project_type"],
                               ai_class=result["predicted_class"], confidence=result["confidence"], scores=result["scores"],
                               app_version=app_version)
    result["submitted"] = {"ref": row["id"][:8].upper(), "lecturer": names[lid], "duplicate": row["is_duplicate"], "mailed": mailed}
    st.session_state["verify_open"] = False
    st.rerun()


# ---------------------------------------------------------------- lecturer page
def lecturer_page(show_html):
    show_html('<div class="hud"><div class="k">Module 07</div><div class="sec" style="margin-top:4px"><b>Papan Pemuka Pensyarah</b><i></i></div></div>')
    if not enabled():
        st.info("Pengesahan pensyarah belum diaktifkan pada app ini.", icon=":material/info:")
        return
    guarded(_lecturer_page, show_html)


def _sign_in(role, lid=None):
    st.session_state["verify_user"] = {"role": role, "id": lid, "seen": time.time()}
    st.query_params.pop("verify", None)
    st.rerun()


def _lecturer_page(show_html):
    v = service()
    u = st.session_state.get("verify_user")
    if u and time.time() - u["seen"] > IDLE_SECONDS:
        u = st.session_state["verify_user"] = None
        st.info("Sesi tamat selepas 2 jam tanpa aktiviti. Log masuk semula.", icon=":material/schedule:")
    me = v.lecturer(u["id"]) if u and u["role"] == "lecturer" else None
    if u and u["role"] == "lecturer" and not me:
        u = st.session_state["verify_user"] = None
    if not u:
        return _login(v)
    u["seen"] = time.time()
    a, b = st.columns([4, 1], vertical_alignment="center")
    a.markdown(f"Log masuk sebagai **{me['name'] if me else 'Admin'}**")
    if b.button("Log keluar", icon=":material/logout:", width="stretch"):
        st.session_state["verify_user"] = None
        st.rerun()
    for msg, ok in st.session_state.pop("verify_flash", []):
        (st.success if ok else st.warning)(msg)
    _dashboard(v, me) if me else _admin(v, show_html)


def _login(v):
    token = st.query_params.get("verify")
    if token:
        # the link signs in only after a click, so an email scanner that opens links cannot use it up
        with st.container(border=True):
            st.write("Anda membuka pautan daripada email AI-WELGRADE.")
            if st.button("Masuk ke papan pemuka", type="primary", icon=":material/login:"):
                _sign_in("lecturer", v.login_token(token))
    t1, t2, t3 = st.tabs(["Email + PIN", "Pautan melalui email", "Admin"])
    with t1, st.form("pin_login"):
        e, p = st.text_input("Email pensyarah"), st.text_input("PIN", type="password", max_chars=12)
        if st.form_submit_button("Log masuk", type="primary"):
            _sign_in("lecturer", v.login_pin(e, p))
    with t2, st.form("link_login"):
        e = st.text_input("Email pensyarah", key="link_email")
        if st.form_submit_button("Hantar pautan"):
            v.request_link(e)
            st.success("Jika email itu berdaftar, pautan log masuk telah dihantar. Semak juga folder Spam.")
    with t3, st.form("admin_login"):
        p = st.text_input("Kata laluan admin", type="password", max_chars=200)
        if st.form_submit_button("Log masuk admin"):
            v.login_admin(p)
            _sign_in("admin")


def _flash(msg, ok=True):
    st.session_state.setdefault("verify_flash", []).append((msg, ok))


def _dashboard(v, me):
    rows = v.for_lecturer(me["id"])
    cols = st.columns(3)
    for c, (k, label) in zip(cols, STATUS.items()):
        c.metric(label, sum(r["status"] == k for r in rows))
    if not rows:
        st.info("Belum ada penghantaran untuk anda.", icon=":material/inbox:")
        return
    f1, f2, f3, f4 = st.columns(4)
    status = f1.selectbox("Status", list(STATUS) + ["all"], format_func=lambda s: STATUS.get(s, "Semua"), key="vf_status")
    klass = f2.selectbox("Kelas", ["Semua"] + sorted({r["class"] for r in rows}), key="vf_class")
    proj = f3.selectbox("Projek", ["Semua"] + sorted({r["project_type"] for r in rows}), key="vf_project")
    day = lambda r: vc.parse(r["created_at"]).astimezone(vc.MYT).date()
    dates = f4.date_input("Tarikh", value=(), key="vf_dates", format="DD/MM/YYYY")
    show = [r for r in rows if (status == "all" or r["status"] == status) and klass in ("Semua", r["class"])
            and proj in ("Semua", r["project_type"]) and (len(dates) < 2 or dates[0] <= day(r) <= dates[1])]
    final = [r for r in rows if r["status"] == "verified" and klass in ("Semua", r["class"]) and proj in ("Semua", r["project_type"])]
    if final:
        crit = list(dict.fromkeys(c for r in final for c in r["final_scores"]))
        df = pd.DataFrame([{"Rujukan": r["id"][:8].upper(), "Nama": r["student_name"], "Kelas": r["class"], "Projek": r["project_type"],
                            "Kelas kimpalan": CLASS_NAMES[r["lecturer_class"]], **{c: r["final_scores"].get(c) for c in crit},
                            "Jumlah": total(r["final_scores"])[0], "Daripada": total(r["final_scores"])[1],
                            "Ulasan": r["lecturer_comment"], "Berulang": "Ya" if r["is_duplicate"] else "",
                            "Disahkan": local_text(r["verified_at"])} for r in final]).map(vc.csv_safe)
        st.download_button(f"Eksport markah muktamad CSV ({len(final)})", df.to_csv(index=False).encode("utf-8-sig"),
                           "AI_Welgrade_markah_muktamad.csv", "text/csv", icon=":material/table_view:")
    if not show:
        st.info("Tiada rekod untuk tapisan ini.", icon=":material/filter_alt:")
        return
    table = pd.DataFrame([{"Pilih": False, "Nama": r["student_name"], "Kelas": r["class"], "Projek": r["project_type"].split(" - ")[0],
                           "AI": CLASS_NAMES[r["ai_class"]], "Keyakinan %": r["ai_confidence"],
                           "Skor AI": f"{total(r['ai_scores'])[0]} / {total(r['ai_scores'])[1]}",
                           "Markah": f"{total(r['final_scores'])[0]} / {total(r['final_scores'])[1]}" if r["final_scores"] else "",
                           "Status": STATUS[r["status"]], "Berulang": "Berulang" if r["is_duplicate"] else "",
                           "Dihantar": local_text(r["created_at"])} for r in show])
    # the key follows the records shown, so ticks can never move to another student after a filter changes
    key = vc.token_hash("".join(r["id"] + r["status"] for r in show))[:12]
    picked = st.data_editor(table, hide_index=True, width="stretch", key=f"vt_{key}", disabled=[c for c in table if c != "Pilih"])
    chosen = [r for r, p in zip(show, picked["Pilih"]) if p and r["status"] == "pending"]
    if chosen:
        _bulk(v, me, chosen)
    st.divider()
    by_id = {r["id"]: r for r in show}
    # labels must be unique: Streamlit matches the choice by its label, and a repeated submission looks the same
    sid = st.selectbox("Buka rekod", list(by_id), key=f"vs_{key}", format_func=lambda i:
                       f"{by_id[i]['student_name']} · {by_id[i]['class']} · {by_id[i]['project_type'].split(' - ')[0]} · {STATUS[by_id[i]['status']]} · {i[:8].upper()}")
    _detail(v, me, by_id[sid])


def _bulk(v, me, chosen):
    with st.container(border=True):
        st.markdown(f"**Sahkan pukal: {len(chosen)} rekod** dengan kelas dan skor AI tanpa perubahan. Semak setiap gambar dahulu.")
        for i in range(0, len(chosen), 5):
            for c, r in zip(st.columns(5), chosen[i:i + 5]):
                c.image(photo(r["image_url"]), width="stretch")
                c.caption(f"{html.escape(r['student_name'])}: {CLASS_NAMES[r['ai_class']]}, {r['ai_confidence']:.0f}%, "
                          f"{total(r['ai_scores'])[0]} / {total(r['ai_scores'])[1]}")
        ok = st.checkbox("Saya telah menyemak semua gambar di atas dan bersetuju dengan skor AI.",
                         key="vb_" + vc.token_hash("".join(r["id"] for r in chosen))[:12])
        if st.button("Sahkan Semua", type="primary", icon=":material/done_all:", disabled=not ok):
            done = failed = 0
            bar = st.progress(0.0, "Mengesahkan...")
            for i, r in enumerate(chosen, 1):
                try:
                    _, mailed = v.approve(me["id"], r["id"], r["ai_class"], r["ai_scores"], bulk=True)
                    done += 1; failed += not mailed
                except VerifyError as e:
                    _flash(f"{r['student_name']}: {e}", False)
                bar.progress(i / len(chosen), f"{i} / {len(chosen)}")
            _flash(f"{done} rekod disahkan.")
            if failed:
                _flash(f"{failed} email gagal dihantar. Buka rekod berkenaan dan tekan Hantar semula email.", False)
            st.rerun()


def _detail(v, me, r):
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.image(photo(r["image_url"]), width="stretch", caption=f"Rujukan {r['id'][:8].upper()} · {local_text(r['created_at'])}")
    with right:
        st.markdown(f"**AI:** {CLASS_NAMES[r['ai_class']]} · keyakinan {r['ai_confidence']:.1f}% · "
                    f"{total(r['ai_scores'])[0]} / {total(r['ai_scores'])[1]}")
        st.caption(f"{r['welding_process']} · {r['project_type']}")
        if r["is_duplicate"]:
            st.warning("Berulang: pelajar ini sudah menghantar projek yang sama semester ini.", icon=":material/content_copy:")
        if r["status"] != "pending":
            if r["status"] == "verified":
                t, m = total(r["final_scores"])
                st.success(f"Disahkan {local_text(r['verified_at'])}: {CLASS_NAMES[r['lecturer_class']]}, {t} / {m}")
                st.dataframe(pd.DataFrame({"Kriteria": list(r["final_scores"]), "AI": [r["ai_scores"][c] for c in r["final_scores"]],
                                           "Muktamad": list(r["final_scores"].values())}), hide_index=True)
                if r["lecturer_comment"]:
                    st.text("Ulasan: " + r["lecturer_comment"])
                st.download_button("PDF muktamad", vc.final_pdf(r, photo(r["image_url"]), me["name"]),
                                   f"AI_Welgrade_Muktamad_{r['id'][:8].upper()}.pdf", "application/pdf", icon=":material/download:")
            else:
                st.error(f"Ditolak {local_text(r['verified_at'])}")
                st.text("Sebab: " + r["reject_reason"])
            if st.button("Hantar semula email", icon=":material/outgoing_mail:"):
                ok = v.send_decision(r)
                _flash("Email dihantar semula." if ok else "Email masih gagal dihantar.", ok)
                st.rerun()
            return
        with st.form(f"ok_{r['id']}"):
            klass = st.radio("Kelas pengesahan", CLASSES, index=CLASSES.index(r["ai_class"]), format_func=CLASS_NAMES.get, horizontal=True)
            scores = {c: st.slider(c, 0, 5, s, key=f"sc_{r['id']}_{c}") for c, s in r["ai_scores"].items()}
            note = st.text_area("Ulasan (pilihan)", max_chars=1500)
            if st.form_submit_button("Sahkan", type="primary", icon=":material/verified:"):
                row, mailed = v.approve(me["id"], r["id"], klass, scores, note)
                _flash(f"{r['student_name']} disahkan: {total(row['final_scores'])[0]} / {total(row['final_scores'])[1]}.")
                if not mailed:
                    _flash("Markah disimpan, tetapi email kepada pelajar gagal. Buka rekod dan tekan Hantar semula email.", False)
                st.rerun()
        with st.form(f"no_{r['id']}"):
            why = st.text_area("Sebab penolakan", max_chars=1500, placeholder="Contoh: gambar kabur, ambil semula dari atas.")
            if st.form_submit_button("Tolak", icon=":material/block:"):
                _, mailed = v.reject(me["id"], r["id"], why)
                _flash(f"{r['student_name']} ditolak." + ("" if mailed else " Email kepada pelajar gagal dihantar."), mailed)
                st.rerun()


# ---------------------------------------------------------------- admin
def _admin(v, show_html):
    t1, t2, t3 = st.tabs(["Pensyarah", "Analitik", "Data"])
    with t1:
        people = v.lecturers(active_only=False)
        if people:
            st.dataframe(pd.DataFrame([{"Nama": p["name"], "Email": p["email"], "Aktif": p["active"]} for p in people]), hide_index=True, width="stretch")
        with st.form("add_lect", clear_on_submit=True):
            st.markdown("**Tambah pensyarah**")
            a, b, c = st.columns(3)
            n, e, p = a.text_input("Nama"), b.text_input("Email"), c.text_input("PIN (6 hingga 12 digit)", type="password", max_chars=12)
            if st.form_submit_button("Tambah", type="primary"):
                v.add_lecturer(n, e, p)
                _flash(f"{n} ditambah."); st.rerun()
        if people:
            names = {p["id"]: p for p in people}
            with st.form("edit_lect", clear_on_submit=True):
                st.markdown("**Ubah pensyarah**")
                a, b, c = st.columns(3)
                lid = a.selectbox("Pensyarah", list(names), format_func=lambda i: f"{names[i]['name']} ({names[i]['email']})")
                act = b.selectbox("Status", ["Tidak berubah", "Aktif", "Tidak aktif"])
                pin = c.text_input("PIN baru (kosongkan jika tiada)", type="password", max_chars=12)
                if st.form_submit_button("Simpan"):
                    v.set_lecturer(lid, {"Aktif": True, "Tidak aktif": False}.get(act), pin or None)
                    _flash("Perubahan disimpan."); st.rerun()
    rows = v.store.select("submissions")
    with t2:
        _analytics(rows)
    with t3:
        n = sum(r["status"] == "verified" and r["consent_dataset"] for r in rows)
        st.markdown(f"**Set data latihan semula:** {n} gambar disahkan dengan persetujuan pelajar.")
        if n and st.button("Sediakan ZIP", icon=":material/model_training:"):
            st.session_state["verify_zip"] = v.dataset_zip()[0]
        if st.session_state.get("verify_zip"):
            st.download_button("Muat turun ZIP", st.session_state["verify_zip"], "AI_Welgrade_retraining_disahkan.zip", "application/zip")
        with st.form("del_sub"):
            st.markdown("**Padam data pelajar (PDPA)**")
            ref = st.text_input("No. rujukan (8 aksara)")
            sure = st.checkbox("Padam rekod dan gambar ini. Tindakan ini tidak boleh dibatalkan.")
            if st.form_submit_button("Padam"):
                hit = [r for r in rows if r["id"][:8].upper() == ref.strip().upper()]
                if len(hit) != 1 or not sure:
                    raise VerifyError("Masukkan no. rujukan yang betul dan tandakan kotak pengesahan.")
                v.delete_submission(hit[0]["id"])
                photo.clear()
                _flash("Rekod dan gambar dipadam."); st.rerun()


def _analytics(rows):
    a = vc.analytics(rows)
    if not a:
        st.info("Analitik akan muncul selepas rekod pertama disahkan.", icon=":material/monitoring:")
        return
    pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    c = st.columns(4)
    c[0].metric("Rekod disahkan", a["n"]); c[1].metric("Ketepatan kelas AI", pct(a["accuracy"]))
    c[2].metric("Dipinda pensyarah", pct(a["changed"])); c[3].metric("Disahkan pukal", a["bulk"])
    st.caption("Baca dengan berhati-hati: pensyarah melihat jawapan AI sebelum menilai, jadi angka ini cenderung lebih tinggi daripada "
               "ujian buta. Untuk laporan rasmi, gunakan juga ujian dengan pensyarah yang menilai tanpa melihat AI.")
    if a["n"] < 30:
        st.caption(f"Baru {a['n']} rekod; angka masih boleh banyak berubah.")
    names = [CLASS_NAMES[k] for k in CLASSES]
    l, r = st.columns(2)
    l.markdown("**Confusion matrix** (baris = pensyarah, lajur = AI)")
    l.dataframe(pd.DataFrame(a["confusion"], index=names, columns=names))
    r.markdown("**Setiap kelas**")
    r.dataframe(pd.DataFrame([{"Kelas": CLASS_NAMES[p["class"]], "Bil.": p["n"], "Precision": pct(p["precision"]), "Recall": pct(p["recall"]),
                               "F1": "-" if p["f1"] is None else f"{p['f1']:.2f}"} for p in a["per_class"]]), hide_index=True)
    st.markdown("**Purata beza skor rubrik (MAE, skala 0 hingga 5)**")
    st.dataframe(pd.DataFrame([{"Kriteria": k, "MAE": round(x, 2)} for k, x in a["mae"].items()]), hide_index=True)
