import os
import asyncio
import requests
import io
import sqlite3
import time
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from pydub import AudioSegment
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message, BufferedInputFile, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.client.session.aiohttp import AiohttpSession

load_dotenv()
TOKEN = os.getenv("BOT_TOKEN")
COLAB_API = os.getenv("COLAB_API")
ADMIN_ID = int(os.getenv("ADMIN_ID", "0"))

session = AiohttpSession(timeout=180)
bot = Bot(token=TOKEN, session=session)
dp = Dispatcher(storage=MemoryStorage())

MAX_TARGET_SECONDS = 45
MAX_SOURCE_SECONDS = 60
MAX_USES_PER_USER = 3
RESET_HOURS = 9
RESET_SECONDS = RESET_HOURS * 3600
MAX_QUEUE_SIZE = 20
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024

DB_PATH = "bot_data.db"

def _db_init():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS usage (
        user_id INTEGER PRIMARY KEY,
        count INTEGER DEFAULT 0,
        first_use_at REAL DEFAULT 0
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT
    )""")
    c.execute("PRAGMA table_info(usage)")
    columns = [row[1] for row in c.fetchall()]
    if "first_use_at" not in columns:
        c.execute("ALTER TABLE usage ADD COLUMN first_use_at REAL DEFAULT 0")
        print("[LOG] Migratsiya: first_use_at ustuni qo'shildi")
    conn.commit()
    conn.close()

def _db_reset_usage(user_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE usage SET count = 0, first_use_at = 0 WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()

def _db_get_usage(user_id: int) -> int:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT count, first_use_at FROM usage WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return 0
    count, first_use_at = row
    if first_use_at and (time.time() - first_use_at) >= RESET_SECONDS:
        _db_reset_usage(user_id)
        return 0
    return count

def _db_get_reset_time(user_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT first_use_at FROM usage WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    conn.close()
    if not row or not row[0]:
        return None
    return datetime.fromtimestamp(row[0] + RESET_SECONDS)

def _db_increment_usage(user_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT count, first_use_at FROM usage WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    if row is None or row[1] == 0:
        c.execute("""INSERT INTO usage (user_id, count, first_use_at) VALUES (?, 1, ?)
                     ON CONFLICT(user_id) DO UPDATE SET count = 1, first_use_at = ?""",
                   (user_id, time.time(), time.time()))
    else:
        c.execute("UPDATE usage SET count = count + 1 WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()

def _db_add_pending(user_id: int):
    _db_increment_usage(user_id)

def _db_decrement_usage(user_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE usage SET count = MAX(count - 1, 0) WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()

def _db_get_setting(key: str, default: str = "") -> str:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT value FROM settings WHERE key = ?", (key,))
    row = c.fetchone()
    conn.close()
    return row[0] if row else default

def _db_set_setting(key: str, value: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""INSERT INTO settings (key, value) VALUES (?, ?)
                 ON CONFLICT(key) DO UPDATE SET value = ?""", (key, value, value))
    conn.commit()
    conn.close()

_db_init()

async def get_usage(user_id):
    return await asyncio.get_running_loop().run_in_executor(None, _db_get_usage, user_id)

async def get_reset_time(user_id):
    return await asyncio.get_running_loop().run_in_executor(None, _db_get_reset_time, user_id)

async def increment_usage(user_id):
    await asyncio.get_running_loop().run_in_executor(None, _db_increment_usage, user_id)

async def add_pending(user_id):
    await asyncio.get_running_loop().run_in_executor(None, _db_add_pending, user_id)

async def decrement_usage(user_id):
    await asyncio.get_running_loop().run_in_executor(None, _db_decrement_usage, user_id)

async def get_setting(key, default=""):
    return await asyncio.get_running_loop().run_in_executor(None, _db_get_setting, key, default)

async def set_setting(key, value):
    await asyncio.get_running_loop().run_in_executor(None, _db_set_setting, key, value)

user_store = {}
user_formats = {}

class States(StatesGroup):
    waiting_target = State()
    waiting_source = State()

convert_queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
NUM_WORKERS = 2  # Kaggle GPU T4 x2 — bir vaqtda 2 ta konversiya

async def queue_worker(worker_id: int):
    print(f"[LOG] Worker #{worker_id} ishga tushdi")
    while True:
        job = await convert_queue.get()
        try:
            await process_conversion(*job, gpu_id=worker_id)
        except Exception as e:
            print(f"[LOG] queue_worker#{worker_id} xato: {e}")
            if ADMIN_ID:
                try:
                    await bot.send_message(ADMIN_ID, f"⚠️ Worker#{worker_id} xato:\n{e}")
                except Exception:
                    pass
        finally:
            convert_queue.task_done()

async def get_audio_bytes(message: Message):
    file_obj = message.voice or message.audio or message.video_note
    if not file_obj:
        return None, None
    file_size = getattr(file_obj, "file_size", None)
    if file_size and file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError("Fayl juda katta (20MB dan oshmasin)")
    if message.voice:
        fmt = "ogg"
    elif message.video_note:
        fmt = "mp4"
    elif message.audio:
        mime = message.audio.mime_type or ""
        if "mp3" in mime or "mpeg" in mime:
            fmt = "mp3"
        elif "wav" in mime:
            fmt = "wav"
        elif "ogg" in mime:
            fmt = "ogg"
        else:
            fmt = "m4a"
    else:
        fmt = "ogg"
    file_info = await bot.get_file(file_obj.file_id)
    file_bytes = await bot.download_file(file_info.file_path)
    return file_bytes.read(), fmt

def get_duration_seconds(audio_bytes: bytes) -> float:
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    return len(audio) / 1000.0

def extract_best_segment(audio_bytes: bytes, max_seconds: int) -> bytes:
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    total_ms = len(audio)
    max_ms = max_seconds * 1000
    if total_ms <= max_ms:
        return audio_bytes
    samples = np.array(audio.get_array_of_samples()).astype(np.float64)
    if audio.channels == 2:
        samples = samples.reshape((-1, 2)).mean(axis=1)
    sample_rate = audio.frame_rate
    window_samples = int(max_seconds * sample_rate)
    step_samples = int(0.5 * sample_rate)
    best_start_sample = 0
    best_energy = -1
    for start in range(0, max(1, len(samples) - window_samples), step_samples):
        window = samples[start:start + window_samples]
        if len(window) == 0:
            continue
        rms = np.sqrt(np.mean(window ** 2))
        if rms > best_energy:
            best_energy = rms
            best_start_sample = start
    best_start_ms = int(best_start_sample / sample_rate * 1000)
    best_end_ms = min(best_start_ms + max_ms, total_ms)
    segment = audio[best_start_ms:best_end_ms]
    out_buffer = io.BytesIO()
    segment.export(out_buffer, format="ogg")
    return out_buffer.getvalue()

async def is_subscribed(user_id: int):
    channel = await get_setting("required_channel", "")
    if not channel:
        return True, True
    try:
        member = await bot.get_chat_member(chat_id=channel, user_id=user_id)
        return member.status in ("member", "administrator", "creator"), True
    except Exception as e:
        print(f"[LOG] is_subscribed xato: {e}")
        return False, False

def sub_keyboard(channel: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="📢 Obuna bo'lish", url=f"https://t.me/{channel.lstrip('@')}")],
        [InlineKeyboardButton(text="✅ Tekshirish", callback_data="check_sub")]
    ])

@dp.message(Command("start"))
async def start(message: Message, state: FSMContext):
    await message.answer(
        "🎭 Do'stingiz ovozida gapirib, uni hangoma qiling!\n\n"
        "1️⃣ Do'stingiz ovozini yuboring (max 45s)\n"
        "2️⃣ O'zingiz gapirib yuboring (max 60s)\n"
        "3️⃣ Tayyor — gapingiz do'stingiz ovozida! 😂\n\n"
        f"⚠️ {MAX_USES_PER_USER} marta, so'ng {RESET_HOURS} soatdan keyin yana ochiladi.\n"
        "⏰ Ish vaqti: 08:00–23:00.\n"
        "⚖️ Faqat hazil uchun. Faqat o'z yoki rozilik bergan ovozdan foydalaning — "
        "suiiste'mol qilsangiz, javobgarlik o'zingizda.\n\n"
        "👇 Do'stingiz ovozini yuboring:"
    )
    await state.set_state(States.waiting_target)

@dp.callback_query(F.data == "check_sub")
async def check_sub_callback(callback: CallbackQuery, state: FSMContext):
    user_id = callback.from_user.id
    subscribed, ok = await is_subscribed(user_id)
    if not ok:
        await callback.answer("⚠️ Tekshirib bo'lmadi, keyinroq urinib ko'ring.", show_alert=True)
        return
    if subscribed:
        await callback.message.delete()
        data = await state.get_data()
        await callback.message.answer("✅ Boshlanmoqda... 3-5 daqiqa davom etadi, kuting.")
        await _enqueue_conversion(callback.message, user_id, data["source_data"], data["source_fmt"], data["target_data"])
        await state.clear()
    else:
        await callback.answer("❌ Hali obuna bo'lmadingiz!", show_alert=True)

def admin_keyboard(channel: str):
    toggle_text = "🔴 Kanalni o'chirish" if channel else "🟢 Kanal qo'shish"
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=toggle_text, callback_data="admin_toggle_channel")]
    ])

@dp.message(Command("admin"))
async def admin_cmd(message: Message):
    if message.from_user.id != ADMIN_ID:
        return
    channel = await get_setting("required_channel", "")
    status = f"Kanal: {channel}" if channel else "Kanal yo'q"
    await message.answer(f"🔧 Admin\n{status}", reply_markup=admin_keyboard(channel))

class AdminStates(StatesGroup):
    waiting_channel = State()

@dp.callback_query(F.data == "admin_toggle_channel")
async def admin_toggle_channel(callback: CallbackQuery, state: FSMContext):
    if callback.from_user.id != ADMIN_ID:
        return
    channel = await get_setting("required_channel", "")
    if channel:
        await set_setting("required_channel", "")
        await callback.message.edit_text("✅ Kanal o'chirildi.", reply_markup=admin_keyboard(""))
    else:
        await callback.message.answer("Kanal username yuboring (@mykanal). Bot shu kanalda admin bo'lishi kerak!")
        await state.set_state(AdminStates.waiting_channel)

@dp.message(AdminStates.waiting_channel)
async def admin_set_channel(message: Message, state: FSMContext):
    if message.from_user.id != ADMIN_ID:
        return
    channel = message.text.strip()
    if not channel.startswith("@"):
        channel = "@" + channel
    try:
        me = await bot.get_me()
        member = await bot.get_chat_member(chat_id=channel, user_id=me.id)
        if member.status not in ("administrator", "creator"):
            await message.answer(f"⚠️ Bot {channel} da admin emas!")
            await state.clear()
            return
    except Exception as e:
        await message.answer(f"❌ Xato: {e}")
        await state.clear()
        return
    await set_setting("required_channel", channel)
    await message.answer(f"✅ Kanal o'rnatildi: {channel}")
    await state.clear()

@dp.message(States.waiting_target, F.voice | F.audio | F.video_note)
async def receive_target(message: Message, state: FSMContext):
    try:
        data, fmt = await get_audio_bytes(message)
    except ValueError as e:
        await message.answer(f"⚠️ {e}")
        return
    except Exception as e:
        print(f"[LOG] target xato: {e}")
        await message.answer("⚠️ Yuklab bo'lmadi, qaytadan yuboring.")
        return

    if not data:
        await message.answer("Audio yuboring!")
        return

    duration = get_duration_seconds(data)
    if duration > MAX_TARGET_SECONDS:
        await message.answer(f"✂️ {duration:.0f}s ekan — {MAX_TARGET_SECONDS}s tozalanmoqda...")
        data = extract_best_segment(data, MAX_TARGET_SECONDS)
        fmt = "ogg"
        duration = MAX_TARGET_SECONDS

    if duration < 30:
        quality_note = (
            f"⚠️ Ovoz {duration:.0f}s ekan — 30s dan kam.\n"
            "Natija unchalik o'xshamasligi mumkin. Yaxshiroq natija uchun "
            "30s dan uzunroq, toza ovoz yuborganingiz ma'qul."
        )
    else:
        quality_note = f"✅ Ovoz {duration:.0f}s — yetarlicha uzun, natija haqqoniy bo'ladi!"

    user_store[message.from_user.id] = data
    user_formats[message.from_user.id] = fmt
    await message.answer(f"{quality_note}\n\n✅ Saqlandi! Endi o'zingiz gapirib yuboring:")
    await state.set_state(States.waiting_source)

@dp.message(States.waiting_target)
async def reject_target(message: Message):
    await message.answer("Audio yuboring!")

@dp.message(States.waiting_source, F.voice | F.audio | F.video_note)
async def receive_source(message: Message, state: FSMContext):
    user_id = message.from_user.id

    current_usage = await get_usage(user_id)
    if user_id != ADMIN_ID and current_usage >= MAX_USES_PER_USER:
        reset_time = await get_reset_time(user_id)
        if reset_time:
            await message.answer(
                f"❌ Limit tugadi. Yana {reset_time.strftime('%d.%m')}, "
                f"soat {reset_time.strftime('%H:%M')} da keling!"
            )
        else:
            await message.answer("❌ Limit tugadi.")
        await state.clear()
        user_store.pop(user_id, None)
        user_formats.pop(user_id, None)
        return

    try:
        source_data, source_fmt = await get_audio_bytes(message)
    except ValueError as e:
        await message.answer(f"⚠️ {e}")
        return
    except Exception as e:
        print(f"[LOG] source xato: {e}")
        await message.answer("⚠️ Yuklab bo'lmadi, qaytadan yuboring.")
        return

    if not source_data:
        await message.answer("Audio yuboring!")
        return

    duration = get_duration_seconds(source_data)
    if duration > MAX_SOURCE_SECONDS:
        await message.answer(f"❌ {duration:.0f}s — {MAX_SOURCE_SECONDS}s dan qisqa yuboring!")
        return

    if user_id not in user_store:
        await message.answer("Avval do'stingiz ovozini yuboring (/start).")
        await state.clear()
        return

    target_data = user_store[user_id]

    channel = await get_setting("required_channel", "")
    if channel:
        subscribed, ok = await is_subscribed(user_id)
        if not ok:
            await message.answer("⚠️ Tekshirib bo'lmadi, keyinroq urinib ko'ring.")
            await state.clear()
            return
        if not subscribed:
            await state.update_data(source_data=source_data, source_fmt=source_fmt, target_data=target_data)
            await message.answer(f"📢 Avval {channel} ga obuna bo'ling:", reply_markup=sub_keyboard(channel))
            return

    await state.clear()
    await _enqueue_conversion(message, user_id, source_data, source_fmt, target_data)

async def _enqueue_conversion(message, user_id, source_data, source_fmt, target_data):
    await add_pending(user_id)
    if convert_queue.full():
        await message.answer("⚠️ Navbat to'la, birozdan keyin urinib ko'ring.")
        await decrement_usage(user_id)
        return
    position = convert_queue.qsize() + 1
    if position > 1:
        await message.answer(f"📋 Navbatda: {position}-o'rin. Kuting...")
    else:
        await message.answer("⏳ Boshlanmoqda... 3-5 daqiqa davom etadi, kuting.")
    target_fmt = user_formats.get(user_id, "ogg")
    user_store.pop(user_id, None)
    user_formats.pop(user_id, None)
    await convert_queue.put((message, user_id, source_data, source_fmt, target_data, target_fmt))

async def notify_admin(text: str):
    if not ADMIN_ID:
        return
    try:
        await bot.send_message(ADMIN_ID, text, disable_web_page_preview=True)
    except Exception as e:
        print(f"[LOG] admin'ga xabar yuborib bo'lmadi: {e}")

async def process_conversion(message, user_id, source_data, source_fmt, target_data, target_fmt, gpu_id=0):
    try:
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(None, lambda: requests.post(
            f"{COLAB_API}/convert",
            files={
                "source": (f"source.{source_fmt}", source_data, f"audio/{source_fmt}"),
                "target": (f"target.{target_fmt}", target_data, f"audio/{target_fmt}"),
            },
            data={"gpu_id": str(gpu_id)},
            timeout=600
        ))
        if response.status_code == 200:
            voice_file = BufferedInputFile(response.content, filename="result.ogg")
            await message.answer_voice(voice=voice_file)
            remaining = MAX_USES_PER_USER - await get_usage(user_id)
            if user_id == ADMIN_ID:
                await message.answer("✅ Tayyor! (Admin: limitsiz)\nYana ishlatish uchun /start bosing.")
            elif remaining > 0:
                await message.answer(f"✅ Tayyor! Yana {remaining} marta bor.\nYana ishlatish uchun /start bosing.")
            else:
                await message.answer("✅ Tayyor! Limit tugadi.")
        else:
            await decrement_usage(user_id)
            await message.answer("⏰ Bot hozir band. Ish vaqti: 08:00–23:00. Keling shu payt! 🙏")
            print(f"[LOG] API xato (status {response.status_code}) User ID: {user_id}")
            await notify_admin(f"⚠️ Bot band bo'lib qoldi.\nUser ID: {user_id}")

    except Exception as e:
        print(f"[LOG] xato: {e}")
        await decrement_usage(user_id)
        await message.answer("⏰ Bot hozir band. Ish vaqti: 08:00–23:00. Keling shu payt! 🙏")
        await notify_admin(f"⚠️ Bot band bo'lib qoldi.\nUser ID: {user_id}")

@dp.message(States.waiting_source)
async def reject_source(message: Message):
    await message.answer("Audio yuboring!")

@dp.message(Command("cancel"))
async def cancel(message: Message, state: FSMContext):
    user_store.pop(message.from_user.id, None)
    user_formats.pop(message.from_user.id, None)
    await state.clear()
    await message.answer("Bekor qilindi.")

async def main():
    print("Bot ishlamoqda...")
    await bot.delete_webhook(drop_pending_updates=True)
    for i in range(NUM_WORKERS):
        asyncio.create_task(queue_worker(i))
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())