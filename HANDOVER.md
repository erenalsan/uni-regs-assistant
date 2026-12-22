# Handover (22.12.2026)

Linux'tan Windows'a geçerken kaldığımız yer. Windows'ta yeni bir Claude oturumu açarsan ilk mesaj olarak şunu yaz:
**"HANDOVER.md'yi oku, kaldığımız yerden devam edelim."** Eski oturumun konuşması ve hafızası Windows'a geçmez.

## Proje

Uni Passau FIM yönetmelikleri (AStuPO/FStuPO) üzerinde soru cevaplayan RAG asistanı. Belgeler Almanca, sorular Almanca
ve İngilizce. Her şey laptopta çalışacak: Ryzen 5 5500U, harici ekran kartı yok, 34 GB RAM. Colab Pro var.

## Durum

- Bütün iş `eval-questions` dalında ve pushlandı. `main` eski, dokunulmadı.
- Arama hazır ve ölçüldü: bge-m3, sorudan program tahmini, ilk 10 adaya reranker, bağlı değişiklik maddeleri.
- Dört dil modeli 224 soruda karşılaştırıldı. Seçim: **Gemma 4 26B**; laptopta yavaş kalırsa **Gemma 4 E4B**.
- `src/` boş, uygulama kodu daha yazılmadı.
- Bütün sayılar, kararlar ve sınırlar: `eval/results.md` (son bölüm Step 8).

## Şimdi yapılacak: hız ölçümü (Windows)

Git, Python ve yaklaşık 30 GB boş disk gerekir. Ollama: https://ollama.com/download

```powershell
git clone -b eval-questions https://github.com/erenalsan/uni-regs-assistant.git
cd uni-regs-assistant
ollama pull gemma4:e4b-it-qat        # 6,1 GB
ollama pull gemma4:26b-a4b-it-qat    # 15,6 GB
python scripts/speed_test.py
```

Tek model için: `python scripts/speed_test.py gemma4:e4b-it-qat`. Laptop prizde olsun, ağır programlar kapalı olsun.
Betik çalışırken ikinci pencerede `ollama ps`, modelin CPU'da mı GPU'da mı çalıştığını gösterir.
`speed_test.py` yalnızca sahte bir sunucuyla denendi, gerçek modelle ilk kez çalışacak.

Önerilen karar kuralı: ortanca süre + 8 saniye (reranker) 60 saniyeyi geçmezse 26B, geçerse E4B.

Sonucu buraya yapıştır (iki tablo ve `ollama ps`), sonra commit'le ve pushla:

```
(boş)
```

## Sonraki adımlar

1. Sonucu `eval/results.md`'ye yaz, modeli kesinleştir.
2. `src/`: arama + cevap üretme, sonra terminal ya da web arayüzü. Kararlar:
   - Model `LLM_MODEL` ortam değişkeninden okunur, varsayılan `gemma4:26b-a4b-it-qat`.
   - Reddetmeyi dil modeli yapar (`NOT_COVERED`), reranker eşiği varsayılan olarak kullanılmaz.
   - Program sorudan her zaman anlaşılmıyor (164 sorunun 82'si adını vermiyor); kullanıcı bir kez seçsin.
   - Prompt'ta parçalar `[P1]` diye adlandırılır, cümle numaraları `[2]` metinde kalır.
3. Cevapları yeni prompt'larla yeniden ölç: ölçülen cevaplar eski prompt'larla alındı, 224'ün 114'ü sonradan değişti.

## Bilinen eksikler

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
