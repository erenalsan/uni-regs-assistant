# Handover (22.12.2026)

Linux'tan Windows'a geçerken kaldığımız yer. Windows'ta yeni bir Claude oturumu açarsan ilk mesaj olarak şunu yaz:
**"HANDOVER.md'yi oku, kaldığımız yerden devam edelim."** Eski oturumun konuşması ve hafızası Windows'a geçmez.

## Proje

Uni Passau FIM yönetmelikleri (AStuPO/FStuPO) üzerinde soru cevaplayan RAG asistanı. Belgeler Almanca, sorular Almanca
ve İngilizce. Geliştirme ve demo Colab'da; laptop: Ryzen 5 5500U, harici ekran kartı yok, 34 GB RAM. Colab Pro var.

## Durum

- Bütün iş `eval-questions` dalında ve pushlandı. `main` eski, dokunulmadı.
- Arama hazır ve ölçüldü: bge-m3, sorudan program tahmini, ilk 10 adaya reranker, bağlı değişiklik maddeleri.
- Dört dil modeli 224 soruda karşılaştırıldı. Karar (23.12.2026): ana model **Gemma 4 26B**,
  Colab L4'te çalışır. Laptopta yavaş kaldı; yerelde çalıştırmak isteyen için seçenek **Gemma 4 E4B**.
- `src/` boş, uygulama kodu daha yazılmadı.
- Bütün sayılar, kararlar ve sınırlar: `eval/results.md` (son bölüm Step 10).

## Hız ölçümü (Windows, 22.12.2026'da yapıldı)

Sonuç: reranker'ın 8 saniyesiyle 26B yaklaşık 137, E4B yaklaşık 63 saniye. Kurala göre **E4B**, ama o da 60 saniyeyi az
farkla aşıyor. Ayrıntı: `eval/results.md`, Step 9. Ölçümü tekrarlamak için:

llama.cpp Windows'ta zaten kurulu, Ollama gerekmez. Git, Python ve modeller için yaklaşık 20 GB boş disk yeter. Gemma 4
yeni bir model: sunucu "unknown model architecture" derse llama.cpp'yi güncelle
(https://github.com/ggml-org/llama.cpp/releases).

```powershell
git clone -b eval-questions https://github.com/erenalsan/uni-regs-assistant.git
cd uni-regs-assistant
```

Birinci pencerede modeli başlat (ilk seferde indirir):

```powershell
# E4B, 5,2 GB
llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf -hff gemma-4-E4B_q4_0-it.gguf --no-mmproj -c 16384 -np 1 --port 8080
```

"server is listening" yazınca ikinci pencerede, repo klasöründe:

```powershell
python scripts/speed_test.py
```

Sonra sunucuyu Ctrl+C ile kapat ve aynısını 26B ile yap:

```powershell
# 26B, 14,4 GB
llama-server -hf google/gemma-4-26B-A4B-it-qat-q4_0-gguf -hff gemma-4-26B_q4_0-it.gguf --no-mmproj -c 16384 -np 1 --port 8080
```

`llama-server` bulunamazsa llama.cpp klasöründeki `llama-server.exe`'nin tam yolunu yaz. Laptop prizde olsun, ağır
programlar kapalı olsun.

Önerilen karar kuralı: ortanca süre + 8 saniye (reranker) 60 saniyeyi geçmezse 26B, geçerse E4B.

Sonucu buraya yapıştır (iki tablo ve sunucunun başta yazdığı CPU/GPU satırları), sonra commit'le ve pushla:

```
question  prompt tokens  read s  answer tokens  write s  total s
q078                846    18.0             61      5.9     23.9
    'For all master programmes in FIM, the Diploma Supplement shows a relative grade if a sufficiently la'
q218               1456    20.1             29      2.7     22.8
    'NOT_COVERED Die bereitgestellten Regelungen geben keine Auskunft dar\xfcber, wie viele Studierende am D'
q125               2144    35.4            202     19.9     55.3
    'Der Pflichtbereich besteht aus folgenden Modulen: Counseling Module als Vorlesung mit 1 SWS und 2 EC'
q172               2754    55.9             22      2.1     58.1
    'NOT_COVERED The regulations you have do not answer which programming language is taught in Programmi'
q175               5655   163.7             23      2.3    166.1
    'NOT_COVERED The regulations you have do not answer whether the university provides free GPU compute '
google/gemma-4-E4B-it-qat-q4_0-gguf: median 55 s per answer, without search and reranking

question  prompt tokens  read s  answer tokens  write s  total s
q078                850    29.5             48      6.5     36.1
    'The Diploma Supplement shows a relative grade, provided that a sufficiently large cohort is availabl'
q218               1460    59.6             28      4.0     63.6
    'NOT_COVERED Die vorliegenden Regelungen enthalten keine Informationen dar\xfcber, wie viele Studierende'
q125               2148   106.8            147     22.6    129.5
    'Der Pflichtbereich im M.Sc. Mathematics besteht aus den folgenden Modulen [P1, P3]:\n* Counseling Mod'
q172               2758   156.0             22      3.4    159.4
    'NOT_COVERED. The provided regulations do not answer which programming language is taught in Programm'
q175               5659   473.1             23      4.2    477.3
    'NOT_COVERED. The provided regulations do not answer whether the university provides free GPU compute'
google/gemma-4-26B-A4B-it-qat-q4_0-gguf: median 129 s per answer, without search and reranking

llama.cpp 0.9.0-dev (build 12121), Vulkan0: AMD Radeon(TM) Graphics (tümleşik), n_threads = 6
26B çalışırken GPU belleği: 11348 MB paylaşılan + 3852 MB ayrılmış, yani model GPU'da. E4B'de ayrıca bakılmadı.
```

## Sonraki adımlar

1. Prompt en fazla 6 parça, tekrar eden alıntılar silinmiş (Step 10). `export_prompts.py`'ye daha eklenmedi.
2. `src/`: arama + cevap üretme, sonra terminal ya da web arayüzü. Kararlar:
   - Dil modeline OpenAI uyumlu `/v1/chat/completions` ile bağlanılır; hem llama-server hem Ollama bunu sunar. Adres
     `LLM_URL`, model adı `LLM_MODEL` ortam değişkeninden okunur. llama-server'da modeli sunucuyu başlatırken seçersin.
   - Reddetmeyi dil modeli yapar (`NOT_COVERED`), reranker eşiği varsayılan olarak kullanılmaz.
   - Program sorudan her zaman anlaşılmıyor (164 sorunun 82'si adını vermiyor); kullanıcı bir kez seçsin.
   - Prompt'ta parçalar `[P1]` diye adlandırılır, cümle numaraları `[2]` metinde kalır.
3. Cevapları yeni prompt'larla yeniden ölç: ölçülen cevaplar eski prompt'larla alındı, 224'ün 114'ü sonradan değişti.

## Bilinen eksikler

- Kalite Ollama'nın QAT sürümleriyle ölçüldü. Google'ın GGUF'ları aynı modellerin QAT sürümü, ama dosya aynı değil;
  cevaplar biraz farklı olabilir.
- SS 2025'ten önce başlayan B.Sc. Informatik ve Internet Computing öğrencilerinin eski tam metinleri elimizde yok.
- Sorular belgelerden türetildi, gerçek sorular daha zor olacak. Testte yalnızca 19 cevapsız soru var.
- Notları tek bir hakem (Gemini) verdi ve o da Gemma'larla aynı aileden.

## Çalışma kuralları (Claude için)

- Kullanıcıyla Türkçe konuş. Kod yorumları İngilizce, kod kolay okunur, fonksiyonlar 25 satırın altında.
- Commit'lere asla co-author ya da Claude imzası ekleme. Yalnızca istenince commit'le ve pushla.
- Seçimler dev sorularıyla yapılır, test yalnızca raporlanır.
- Hataları ve sınırları açıkça söyle, bahane üretme. Cevaplar belgelerde ne yazıyorsa ona uyar.

## Repoda olmayanlar

`data/` git'te yok. Hız ölçümü için gerekmez. Projenin tamamını Windows'ta çalıştırmak istersen (Linux'ta Python 3.14 ile
çalışıyordu, Windows'ta denenmedi; DOCX dosyaları için LibreOffice gerekir):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers sentencepiece sacremoses pymupdf
python scripts/download.py
python scripts/extract.py
python scripts/chunk.py
python scripts/eval_retrieval.py --rerank
```

İlk çalıştırma yaklaşık 5 GB model indirir ve önbellek olmadığı için reranker uzun sürer.

Yalnızca Linux'ta duranlar, `data/processed/handover/` içinde: dört modelin ham cevapları (Drive'da da var:
`uni-regs/answers_bb612c20`), o koşunun prompt'ları, hakem betiği `judge.py` ve notları. `judge.py` içindeki `/tmp`
yolları yeniden kullanmadan önce düzeltilmeli.
