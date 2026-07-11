import logging
import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from io import BytesIO
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ConversationHandler, ContextTypes

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Состояния для диалогов
COLLAB_INPUT = 1
CONTENT_INPUT = 2

#копируем исходный сцв
tracks = pd.read_csv('spotify_data_clean.csv')
df = tracks.copy()

#парсим жанры в список
def parse_genres(cell):
    if pd.isna(cell):
        return []
    if isinstance(cell, str):
        return [g.strip() for g in cell.split(',')]
    return []

#добавляем колонку список жанров к исходной таблице
df['genre_list'] = df['artist_genres'].apply(parse_genres)

#создать новую табл с удалить строки с пустыми значениями по популярноти и длит и ресет индексов
df_clean = df.dropna(subset=['track_popularity', 'track_duration_min','track_popularity','artist_popularity','artist_followers']).copy()
df_clean.reset_index(drop=True, inplace=True)

#нормализация столбцов от 0 до 1 и удаление ненужного
min_pop = df_clean['track_popularity'].min()
max_pop = df_clean['track_popularity'].max()
min_art_pop = df_clean['artist_popularity'].min()
max_art_pop = df_clean['artist_popularity'].max()
min_foll = df_clean['artist_followers'].min()
max_foll = df_clean['artist_followers'].max()
df_clean['artist_followers_norm'] = (df_clean['artist_followers'] - min_foll) / (max_foll - min_foll) if max_foll != min_foll else 0
df_clean['artist_popularity_norm'] = (df_clean['artist_popularity'] - min_art_pop) / (max_art_pop - min_art_pop) if max_art_pop != min_art_pop else 0
df_clean['track_popularity_norm'] = (df_clean['track_popularity'] - min_pop) / (max_pop - min_pop) if max_pop != min_pop else 0
min_dur = df_clean['track_duration_min'].min()
max_dur = df_clean['track_duration_min'].max()
df_clean['duration_norm'] = (df_clean['track_duration_min'] - min_dur) / (max_dur - min_dur) if max_dur != min_dur else 0
df_clean = df_clean.drop(columns=['artist_followers','explicit','track_duration_min','artist_popularity','track_number','track_popularity','artist_genres','album_id','album_name','album_release_date','album_total_tracks','album_type'])
df_clean.reset_index(drop=True, inplace=True)

#для поиска похожих названий
def levenshtein(word1, word2):
    word1, word2 = word1.lower(), word2.lower()
    n, m = len(word1), len(word2)
    if n > m:
        word1, word2 = word2, word1
        n, m = m, n
    current_row = list(range(n + 1))
    for i in range(1, m + 1):
        prev_row, current_row = current_row, [i] + [0] * n
        for j in range(1, n + 1):
            add = prev_row[j] + 1
            delete = current_row[j - 1] + 1
            change = prev_row[j - 1] + (word1[j - 1] != word2[i - 1])
            current_row[j] = min(add, delete, change)
    return current_row[n]

def find_similar_tracks(query, track_list, max_distance=3, top_n=10):
    query_lower = query.lower()
    scores = []
    for track in track_list:
        track_lower = track.lower()
        if query_lower == track_lower:
            scores.append((track, 0))
        elif track_lower.startswith(query_lower):
            scores.append((track, 0.5))
        elif query_lower in track_lower:
            scores.append((track, 1))
        else:
            dist = levenshtein(query, track)
            if dist <= max_distance:
                scores.append((track, dist))
    scores.sort(key=lambda x: x[1])
    return [t for t, _ in scores[:top_n]]

#жаккард списки - общие/уникальные лучше-больше
def jaccard_similarity(list1, list2):
    set1 = set(list1) if isinstance(list1, list) else set()
    set2 = set(list2) if isinstance(list2, list) else set()
    if not set1 and not set2:
        return 0.0
    inter = len(set1 & set2)
    union = len(set1 | set2)
    return inter / union if union else 0.0
#евклид числовые
#сходство трека по попул и длит
def track_numeric_sim(row1, row2):
    dist = math.sqrt((row1['track_popularity_norm'] - row2['track_popularity_norm']) ** 2 +
                     (row1['duration_norm'] - row2['duration_norm']) ** 2)
    return 1 - (dist / math.sqrt(2))
#сходство артиста по популярности и фолловерам
def artist_numeric_sim(row1, row2):
    dist = math.sqrt((row1['artist_popularity_norm'] - row2['artist_popularity_norm']) ** 2 +
                     (row1['artist_followers_norm'] - row2['artist_followers_norm']) ** 2)
    return 1 - (dist / math.sqrt(2))
#весы
def combined_similarity(row1, row2, w_track=0.35, w_artist_num=0.2, w_gen=0.45):
    s_track = track_numeric_sim(row1, row2)
    s_artist = artist_numeric_sim(row1, row2)
    s_gen = jaccard_similarity(row1['genre_list'], row2['genre_list'])

    #сумма весов должна быть равна 1
    return (w_track * s_track) + (w_artist_num * s_artist) + (w_gen * s_gen)
#похожие треки
def get_content_recommendations(track_name, top_n=5):
    #поиск подходящего трека по названию
    matches = df_clean[df_clean['track_name'].str.lower().str.contains(track_name.lower(), na=False)]
    #если нет схожих - берем расст левенштейна
    if len(matches) == 0:
        all_names = df_clean['track_name'].tolist()
        similar = find_similar_tracks(track_name, all_names, max_distance=5, top_n=10)
        if similar:
            matches = df_clean[df_clean['track_name'].isin(similar)]
        if len(matches) == 0:
            return None, f"Трек '{track_name}' не найден."
    #если нашли больше 1 возвращаем список найденных для уточнения
    if len(matches) > 1:
        return None, matches  # вернём DataFrame для выбора
    #иначе таргет
    else:
        target = matches.iloc[0]
    #список похожие
    similarities = []
    # проходим по всем сторкам
    for _, row in df_clean.iterrows():
        #пропускаем одинаковые
        if row['track_name'] == target['track_name'] and row['artist_name'] == target['artist_name']:
            continue
        #ищем сходство
        sim = combined_similarity(target, row)
        #добавляем в список кортеж
        similarities.append((row['track_name'], row['artist_name'], sim))
    #сортируем по сходству по убыв
    similarities.sort(key=lambda x: x[2], reverse=True)
    #вернули самый похожий и список топ-н похожих
    return (target['track_name'], target['artist_name']), similarities[:top_n]

#загрузили табл с оценками
ratings = pd.read_csv('synthetic_music_ratings.csv')
#делаем матрицу где строки-id столбцы-трек элементы-оценка заполнили 0
user_item_matrix = ratings.pivot_table(
    index='user_id', columns='track_name', values='rating'
).fillna(0)
#получили список назв треков
all_tracks = user_item_matrix.columns.tolist()
#выч ценриров матр(вычли из текущей оценки среднюю оценку)
centered_matrix = user_item_matrix.sub(user_item_matrix.mean(axis=1), axis=0)
#мапа ключ-id значение-тип польз и лист всех типов
user_type_map = ratings.groupby('user_id')['user_type'].first().to_dict()
user_types_list = [user_type_map.get(uid, 'unknown') for uid in user_item_matrix.index]

#похожие пользователи user_ratings-словарь{название_трека: оценка}
def get_collab_recommendations(user_ratings, top_k=10, top_n=5):
    #создали вектор треков и заполнили 0
    user_vector = pd.Series(index=all_tracks, dtype=float).fillna(0)
    #заполнили вектор значениями из словаря user_ratings
    for title, rating in user_ratings.items():
        if title in user_vector.index:
            user_vector[title] = rating
    #список косинусного сходства для графика без центрирования
    sim_scores_graph = cosine_similarity([user_vector], user_item_matrix)[0]
    #центрирование
    user_mean = user_vector[user_vector > 0].mean()
    user_centered = user_vector - (user_mean if not np.isnan(user_mean) else 0)
    #вычисление косин сходства [0,0.5,0.1,1,-0.1]
    sim_scores = cosine_similarity([user_centered], centered_matrix)[0]
    #возв список топ-к индексов отсорт знач по убыв[3,1,2]
    similar_users_idx = np.argsort(sim_scores)[::-1][:top_k]
    #список соотв знач[1,0.5,0.1]
    sim_values = sim_scores[similar_users_idx]
    #список треков-кандидатов
    candidates = {}
    #проход по мапе{3:1,1:0.5,2:0.1}
    for idx, sim in zip(similar_users_idx, sim_values):
        #берем юзера из матрицы по индексу из мапы
        user = user_item_matrix.index[idx]
        #извлекли строку оценок для юзера как вектор
        user_ratings_raw = user_item_matrix.loc[user]
        #кортеж(id:value) для оценок > 4
        for track, rating in user_ratings_raw[user_ratings_raw >= 4].items():
            #если нет в исходном и в списке кандидатов - 0
            if track not in user_ratings and track not in candidates:
                candidates[track] = 0.0
            # если нет в исходном - добавляем значение
            if track not in user_ratings:
                candidates[track] += rating * sim
    #если ничего не добавили - пустой
    if not candidates:
        return [], sim_scores_graph
    #возврат кортежа отсорт по наиб знач
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_candidates[:top_n], sim_scores_graph

#рисуем график пользователей
def plot_user_type_similarity(sim_scores, user_types):
    df_sim = pd.DataFrame({'user_type': user_types, 'similarity': sim_scores})
    grouped = df_sim.groupby('user_type', as_index=False)['similarity'].mean()
    grouped = grouped.sort_values('similarity', ascending=False)

    plt.figure(figsize=(14, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, len(grouped)))
    bars = plt.bar(grouped['user_type'], grouped['similarity'], color=colors, edgecolor='black', linewidth=1.2)

    plt.title('Сходство ваших предпочтений с профилями синтетических пользователей', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Тип пользователя', fontsize=14, fontweight='bold')
    plt.ylabel('Среднее косинусное сходство', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)

    max_sim = grouped['similarity'].max()
    min_sim = grouped['similarity'].min()
    if max_sim > 0:
        plt.ylim(min(0, min_sim * 1.1), max_sim * 1.15)
    else:
        plt.ylim(min_sim * 1.1, 0.1)

    for bar in bars:
        height = bar.get_height()
        label_y = height if height > 0 else height - 0.01
        va = 'bottom' if height > 0 else 'top'
        plt.text(bar.get_x() + bar.get_width()/2., label_y, f'{height:.4f}', ha='center', va=va, fontsize=11, fontweight='bold')

    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.axhline(y=0, color='red', linestyle='-', linewidth=0.8, alpha=0.7)
    plt.tight_layout()

    img = BytesIO()
    plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
    img.seek(0)
    plt.close()
    return img

async def start(update: Update,context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Я музыкальный рекомендательный бот.\n\n"
        "Доступные команды:\n"
        "/collab — коллаборативная фильтрация (оцените несколько треков)\n"
        "/content — контентная фильтрация (найти похожие по свойствам)\n"
        "/help — помощь\n"
        "/cancel — отменить текущий диалог"
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Помощь\n\n"
        "1.Коллаборативная фильтрация — вы оцениваете треки, а я ищу похожих пользователей и рекомендую треки, которые им понравились.\n"
        "2.Контентная фильтрация* — вы вводите название трека, а я нахожу похожие по жанрам, длительности и популярности.\n\n",
        parse_mode='Markdown'
    )

async def cancel(update: Update,context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Диалог отменён. Возврат в главное меню.")
    return ConversationHandler.END

async def collab_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data['ratings'] = {}
    await update.message.reply_text(
        "коллаборативная фильтрация\n"
        "Оцените несколько треков от 1 до 5.\n"
        "Вводите название трека, затем оценку. После завершения введите: 'стоп'\n\n"
        "Совет: оцените минимум 10-15 треков для лучших результатов!\n\n"
        "Пример:\n"
        "Название: Flowers\n"
        "Оценка: 5\n\n"
        "Для отмены введите /cancel",
        parse_mode='Markdown'
    )
    # Показываем топ‑20 популярных треков
    track_counts = user_item_matrix.sum(axis=0).sort_values(ascending=False)
    top_tracks = list(track_counts.head(20).items())
    msg = "Популярные треки в базе:\n"
    for i, (track, cnt) in enumerate(top_tracks, 1):
        msg += f"{i}. {track} ({int(cnt)} оценок)\n"
    await update.message.reply_text(msg, parse_mode='Markdown')
    return COLLAB_INPUT

async def collab_input(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    user_data = context.user_data

    # 1. Обработка подтверждения (если мало оценок)
    if user_data.get('wait_confirm'):
        if text.lower() in ['да', 'yes', 'y', 'д']:
            user_data['wait_confirm'] = False
            return await compute_recommendations(update, context, user_data.get('ratings', {}))
        else:
            await update.message.reply_text("Ок, возврат в меню. Попробуйте оценить больше треков.")
            return ConversationHandler.END

    # 2. Обработка команды "стоп"
    if text.lower() == 'стоп':
        user_ratings = user_data.get('ratings', {})
        if not user_ratings:
            await update.message.reply_text("Вы не ввели ни одной оценки. Возврат в меню.")
            return ConversationHandler.END

        if len(user_ratings) < 5:
            await update.message.reply_text(
                f"Вы оценили всего {len(user_ratings)} трека. Для точности нужно 5+. Продолжить? (да/нет)"
            )
            user_data['wait_confirm'] = True
            return COLLAB_INPUT
        return await compute_recommendations(update, context, user_ratings)

    # 3. ЛОГИКА ВВОДА: Название или Оценка
    # Проверяем, ждем ли мы сейчас оценку (число)
    if user_data.get('waiting_for') == 'rating':
        try:
            rating = float(text.replace(',', '.'))  # На случай если введут "4,5"
            if 1 <= rating <= 5:
                title = user_data.pop('temp_title')

                # Проверка наличия в базе
                if title not in all_tracks:
                    similar = find_similar_tracks(title, all_tracks)
                    if similar:
                        await update.message.reply_text(
                            f"Трек '{title}' не найден. Может, вы имели в виду:\n" + "\n".join(similar))
                    else:
                        await update.message.reply_text(f"Трек '{title}' не найден. Попробуйте другой.")
                    user_data['waiting_for'] = 'title'
                    return COLLAB_INPUT

                # Сохраняем оценку
                user_data.setdefault('ratings', {})[title] = rating
                await update.message.reply_text(
                    f"Добавлено: {title} — {rating}\n\nВведите следующий трек (или 'стоп'):")
                user_data['waiting_for'] = 'title'
                return COLLAB_INPUT
            else:
                await update.message.reply_text("Пожалуйста, введите число от 1 до 5.")
                return COLLAB_INPUT
        except ValueError:
            # Если ввели текст вместо числа, когда мы ждали оценку
            await update.message.reply_text(f"Ожидалась оценка для '{user_data.get('temp_title')}'. Введите число 1-5.")
            return COLLAB_INPUT

    # 4. Если мы ждем название трека (по умолчанию)
    user_data['temp_title'] = text
    user_data['waiting_for'] = 'rating'
    await update.message.reply_text(f"Введите оценку для '{text}' (от 1 до 5):")
    return COLLAB_INPUT

async def compute_recommendations(update: Update, context: ContextTypes.DEFAULT_TYPE,user_ratings):
    await update.message.reply_text("Ищем похожих пользователей")
    recommendations, sim_scores = get_collab_recommendations(user_ratings, top_k=10, top_n=5)

    try:
        img = plot_user_type_similarity(sim_scores, user_types_list)
        await update.message.reply_photo(photo=img, caption="Ваше сходство с типами пользователей")
    except Exception as e:
        logger.error(f"Ошибка графика: {e}")
        await update.message.reply_text("Не удалось построить график сходства, но рекомендации готовы:")

    if not recommendations:
        await update.message.reply_text("Не удалось найти рекомендации. Попробуйте оценить другие треки.")
    else:
        msg = "Рекомендуемые треки (коллаборативная фильтрация):\n"
        for i, (title, score) in enumerate(recommendations, 1):
            msg += f"{i}. {title} — прогноз: {score:.2f} \n"
        await update.message.reply_text(msg, parse_mode='Markdown')

    return ConversationHandler.END

async def content_start(update: Update,context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Контентная фильтрация\n"
        "Введите название трека (или часть названия), чтобы найти похожие треки по свойствам.",
        parse_mode='Markdown'
    )
    return CONTENT_INPUT

async def content_input(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()

    # Если есть ожидающие варианты выбора
    if 'content_matches' in context.user_data:
        matches = context.user_data.pop('content_matches')
        if text.isdigit():
            idx = int(text) - 1
            if 0 <= idx < len(matches):
                target = matches.iloc[idx]
            else:
                await update.message.reply_text("Неверный номер. Попробуйте снова /content.")
                return ConversationHandler.END
        else:
            exact = matches[matches['track_name'].str.lower() == text.lower()]
            if len(exact) == 1:
                target = exact.iloc[0]
            else:
                await update.message.reply_text("Название не найдено. Попробуйте снова /content.")
                return ConversationHandler.END

        # Вычисляем похожие для выбранного трека
        similarities = []
        for _, row in df_clean.iterrows():
            if row['track_name'] == target['track_name'] and row['artist_name'] == target['artist_name']:
                continue
            sim = combined_similarity(target, row)
            similarities.append((row['track_name'], row['artist_name'], sim))
        similarities.sort(key=lambda x: x[2], reverse=True)
        recs = similarities[:5]

        msg = f"Треки, похожие на:\n{target['track_name']}—{target['artist_name']}\n\n"
        for i, (t_name, a_name, sim) in enumerate(recs, 1):
            msg += f"{i}. *{t_name}*\n   Исполнитель: {a_name}\n   Сходство: {sim:.3f}\n\n"
        await update.message.reply_text(msg, parse_mode='Markdown')
        return ConversationHandler.END

    # Первый ввод – поиск трека
    result = get_content_recommendations(text, top_n=5)

    if result[0] is None:
        if isinstance(result[1], pd.DataFrame):
            matches = result[1]
            if len(matches) == 0:
                await update.message.reply_text(f"Трек '{text}' не найден.")
                return ConversationHandler.END
            msg = "🔍 Найдено несколько вариантов:\n"
            for i, row in enumerate(matches.itertuples(), 1):
                msg += f"{i}. {row.track_name} - {row.artist_name}\n"
            msg += "\nВведите номер или точное название:"
            await update.message.reply_text(msg)
            context.user_data['content_matches'] = matches
            return CONTENT_INPUT
        else:
            await update.message.reply_text(result[1])
            return ConversationHandler.END
    else:
        target_name, target_artist = result[0]
        recs = result[1]
        msg = f"Треки, похожие на:\n{target_name}—{target_artist}\n\n"
        for i, (t_name, a_name, sim) in enumerate(recs, 1):
            msg += f"{i}. {t_name}\n   Исполнитель: {a_name}\n   Сходство: {sim:.3f}\n\n"
        await update.message.reply_text(msg, parse_mode='Markdown')
        return ConversationHandler.END


def main():
    token = "8667204943:AAF_qRjZF2QxfMypM_p-XbFHoM9zQZ2AiQA"
    application = (
        Application.builder()
        .token(token)
        .connect_timeout(10)
        .read_timeout(10)
        .build()
    )
    # Обработчики команд
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("cancel", cancel))
    # Коллаборативная фильтрация
    collab_conv = ConversationHandler(
        entry_points=[CommandHandler("collab", collab_start)],
        states={
            COLLAB_INPUT: [MessageHandler(filters.TEXT & ~filters.COMMAND, collab_input)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )
    application.add_handler(collab_conv)
    # Контентная фильтрация
    content_conv = ConversationHandler(
        entry_points=[CommandHandler("content", content_start)],
        states={
            CONTENT_INPUT: [MessageHandler(filters.TEXT & ~filters.COMMAND, content_input)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )
    application.add_handler(content_conv)
    # Запускаем бота
    application.run_polling()
if __name__ == '__main__':
    main()