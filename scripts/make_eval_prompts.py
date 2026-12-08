#!/usr/bin/env python
"""Curated bilingual evaluation prompts -> eval_prompts/bilingual_prompts.jsonl

60 prompts written for this project (not taken from any dataset, so they cannot
occur in the training data; build_sft.py additionally removes any SFT example
sharing an 8-gram with them):

    task           prompt in Urdu   prompt in English
    qa                   10               10
    summarization        10               10
    translation    10 (ur->en)      10 (en->ur)   (instruction language varies)

Fields: id, task, lang (language of the instruction), expected_lang (language the
answer must be in), prompt, reference (gold answer / summary / translation;
"open" questions carry a short rubric instead), open (bool).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "eval_prompts" / "bilingual_prompts.jsonl"

QA_UR = [
    ("پاکستان کا قومی شاعر کون ہے؟ ان کی ایک مشہور کتاب کا نام بھی بتائیں۔",
     "علامہ محمد اقبال پاکستان کے قومی شاعر ہیں۔ ان کی مشہور کتابوں میں بانگِ درا شامل ہے۔", False),
    ("سطح سمندر پر پانی کتنے درجہ حرارت پر ابلتا ہے؟",
     "سطح سمندر پر پانی 100 ڈگری سینٹی گریڈ پر ابلتا ہے۔", False),
    ("ضیائی تالیف (فوٹو سنتھیسس) کا عمل مختصراً سمجھائیں۔",
     "پودے سورج کی روشنی کی مدد سے پانی اور کاربن ڈائی آکسائیڈ سے گلوکوز بناتے ہیں اور آکسیجن خارج کرتے ہیں۔", False),
    ("ایک دکاندار نے 500 روپے کی چیز پر 20 فیصد رعایت دی۔ گاہک نے کتنے روپے ادا کیے؟",
     "20 فیصد رعایت 100 روپے بنتی ہے، اس لیے گاہک نے 400 روپے ادا کیے۔", False),
    ("صحت مند رہنے کے لیے تین اچھی عادات بتائیں۔",
     "کھلا سوال: تین معقول عادات، مثلاً متوازن غذا، روزانہ ورزش اور پوری نیند، صاف اردو میں۔", True),
    ("دریائے سندھ کہاں سے نکلتا ہے اور کس سمندر میں گرتا ہے؟",
     "دریائے سندھ تبت کے علاقے سے نکلتا ہے اور پاکستان سے گزر کر بحیرۂ عرب میں گرتا ہے۔", False),
    ("کمپیوٹر کی عارضی یادداشت (RAM) اور ہارڈ ڈسک میں کیا فرق ہے؟",
     "RAM تیز مگر عارضی یادداشت ہے جو بجلی بند ہونے پر مٹ جاتی ہے، جبکہ ہارڈ ڈسک ڈیٹا کو مستقل طور پر محفوظ رکھتی ہے۔", False),
    ("اگر آج منگل ہے تو آج سے دس دن بعد کون سا دن ہوگا؟",
     "سات دن بعد پھر منگل ہوگا اور اس کے تین دن بعد جمعہ، لہٰذا جواب جمعہ ہے۔", False),
    ("امتحان کی تیاری کے لیے ایک ہفتے کا مختصر منصوبہ بنائیں۔",
     "کھلا سوال: دن وار منظم منصوبہ (مضامین کی تقسیم، دہرائی، پرانے پرچے، آرام)، صاف اردو میں۔", True),
    ("قائداعظم محمد علی جناح کب اور کہاں پیدا ہوئے؟",
     "قائداعظم محمد علی جناح 25 دسمبر 1876 کو کراچی میں پیدا ہوئے۔", False),
]

QA_EN = [
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", False),
    ("Explain in simple terms why the sky looks blue during the day.",
     "Sunlight is scattered by air molecules, and shorter blue wavelengths are scattered much more than red "
     "ones (Rayleigh scattering), so blue light reaches our eyes from all directions.", False),
    ("A train travels 180 kilometres in 2 hours. What is its average speed?",
     "Its average speed is 180 / 2 = 90 kilometres per hour.", False),
    ("What are three benefits of learning a second language?",
     "Open question: three sensible benefits, e.g. better job opportunities, travel and cultural understanding, "
     "cognitive benefits; clear English.", True),
    ("Who wrote the novel 'Pride and Prejudice'?", "Jane Austen wrote 'Pride and Prejudice' (1813).", False),
    ("What is the difference between weather and climate?",
     "Weather is the short-term state of the atmosphere at a place; climate is the average pattern of weather "
     "over many years.", False),
    ("A rectangle is 8 cm long and 5 cm wide. What is its area?", "The area is 8 x 5 = 40 square centimetres.", False),
    ("Give two tips for writing a polite email to a teacher.",
     "Open question: two useful tips, e.g. a clear subject line and respectful greeting, concise message, "
     "proofreading; clear English.", True),
    ("What causes the seasons on Earth?",
     "The tilt of Earth's axis (about 23.5 degrees) changes how directly sunlight hits each hemisphere during the "
     "year; it is not the distance from the Sun.", False),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in the solar system.", False),
]

SUM_UR = [
    ("لاہور کی ضلعی انتظامیہ نے شہر میں فضائی آلودگی کم کرنے کے لیے شجرکاری مہم کا آغاز کیا ہے۔ مہم کے پہلے مرحلے میں "
     "سکولوں، پارکوں اور بڑی سڑکوں کے کنارے پچاس ہزار پودے لگائے جائیں گے۔ حکام کا کہنا ہے کہ طلبہ کو بھی اس مہم میں "
     "شامل کیا جائے گا اور ہر طالب علم کو ایک پودے کی دیکھ بھال کی ذمہ داری دی جائے گی۔ ماہرین کے مطابق درخت نہ صرف "
     "ہوا کو صاف کرتے ہیں بلکہ گرمیوں میں درجہ حرارت بھی کم رکھتے ہیں، تاہم انہوں نے زور دیا کہ پودے لگانے کے بعد ان "
     "کی باقاعدہ نگہداشت بھی اتنی ہی ضروری ہے۔",
     "لاہور میں فضائی آلودگی کم کرنے کے لیے پچاس ہزار پودے لگانے کی مہم شروع کی گئی ہے جس میں طلبہ بھی حصہ لیں گے۔ "
     "ماہرین کے مطابق درخت ہوا صاف اور درجہ حرارت کم کرتے ہیں مگر ان کی نگہداشت بھی ضروری ہے۔"),
    ("ملک کے کئی شہروں میں زیرِ زمین پانی کی سطح تیزی سے نیچے جا رہی ہے۔ ماہرین کا کہنا ہے کہ ٹیوب ویلوں کا بے دریغ "
     "استعمال، بارش کے پانی کو ذخیرہ نہ کرنا اور آبادی میں اضافہ اس کی بڑی وجوہات ہیں۔ ایک حالیہ رپورٹ کے مطابق اگر "
     "یہی صورتحال برقرار رہی تو آئندہ دس برسوں میں بعض علاقوں میں پینے کے پانی کی شدید قلت پیدا ہو سکتی ہے۔ رپورٹ میں "
     "تجویز دی گئی ہے کہ گھروں اور سرکاری عمارتوں میں بارش کا پانی جمع کرنے کے نظام لازمی قرار دیے جائیں اور زراعت میں "
     "پانی بچانے والے طریقے اپنائے جائیں۔",
     "ٹیوب ویلوں کے زیادہ استعمال، بارش کا پانی ذخیرہ نہ کرنے اور بڑھتی آبادی کی وجہ سے زیرِ زمین پانی کی سطح گر رہی ہے "
     "اور دس برسوں میں قلت کا خطرہ ہے۔ رپورٹ نے بارش کا پانی جمع کرنے اور زراعت میں پانی کی بچت کی تجویز دی ہے۔"),
    ("پاکستان میں آن لائن فری لانسنگ نوجوانوں کے لیے روزگار کا اہم ذریعہ بنتی جا رہی ہے۔ ہزاروں نوجوان گرافک ڈیزائن، "
     "ویب ڈویلپمنٹ اور مواد نویسی جیسی خدمات بیرونِ ملک کے گاہکوں کو فراہم کر رہے ہیں۔ تاہم فری لانسرز کو سست انٹرنیٹ، "
     "بجلی کی بندش اور بین الاقوامی ادائیگیاں وصول کرنے میں مشکلات کا سامنا رہتا ہے۔ حکومت نے حال ہی میں فری لانسرز "
     "کے لیے تربیتی پروگرام اور خصوصی بینک اکاؤنٹس متعارف کرانے کا اعلان کیا ہے تاکہ اس شعبے کو مزید فروغ دیا جا سکے۔",
     "پاکستان میں فری لانسنگ نوجوانوں کے روزگار کا بڑا ذریعہ بن رہی ہے لیکن انہیں انٹرنیٹ، بجلی اور ادائیگیوں کے مسائل "
     "درپیش ہیں۔ حکومت نے تربیتی پروگرام اور خصوصی بینک اکاؤنٹس متعارف کرانے کا اعلان کیا ہے۔"),
    ("گزشتہ روز کھیلے گئے ٹی ٹوئنٹی میچ میں مقامی ٹیم نے آخری اوور میں چھ رنز درکار ہونے کے باوجود شاندار کامیابی حاصل "
     "کی۔ پہلے بیٹنگ کرتے ہوئے مہمان ٹیم نے مقررہ اوورز میں ایک سو پینسٹھ رنز بنائے تھے۔ جواب میں میزبان ٹیم کے ابتدائی "
     "تین کھلاڑی جلد آؤٹ ہو گئے، مگر نوجوان بلے باز نے نصف سنچری بنا کر ٹیم کو سنبھالا۔ آخری گیند پر چوکا لگا کر میچ "
     "جیتنے والے کھلاڑی کو میچ کا بہترین کھلاڑی قرار دیا گیا۔",
     "میزبان ٹیم نے ایک سو پینسٹھ رنز کا ہدف آخری گیند پر چوکا لگا کر حاصل کر لیا۔ ابتدائی وکٹیں گرنے کے بعد نوجوان بلے "
     "باز کی نصف سنچری نے ٹیم کو فتح دلائی۔"),
    ("محکمہ صحت نے برسات کے موسم میں ڈینگی کے پھیلاؤ کے خدشے کے پیشِ نظر شہریوں کے لیے ہدایات جاری کی ہیں۔ ہدایات "
     "کے مطابق گھروں میں پانی جمع نہ ہونے دیا جائے، پانی کی ٹنکیوں کو ڈھانپ کر رکھا جائے اور مچھر دانی کا استعمال کیا "
     "جائے۔ محکمے نے بتایا کہ تیز بخار، جسم میں درد اور آنکھوں کے پیچھے درد ڈینگی کی عام علامات ہیں اور ایسی صورت میں "
     "فوری طور پر قریبی ہسپتال سے رجوع کرنا چاہیے۔ سرکاری ہسپتالوں میں ڈینگی کے مریضوں کے لیے علیحدہ وارڈ بھی قائم کر "
     "دیے گئے ہیں۔",
     "محکمہ صحت نے برسات میں ڈینگی سے بچاؤ کے لیے پانی جمع نہ ہونے دینے اور مچھر دانی استعمال کرنے کی ہدایت کی ہے۔ تیز "
     "بخار اور جسم درد کی صورت میں فوراً ہسپتال جانے کا کہا گیا ہے جہاں علیحدہ وارڈ قائم ہیں۔"),
    ("کورونا وبا کے دوران شروع ہونے والی آن لائن کلاسز اب بھی کئی جامعات میں جاری ہیں۔ طلبہ کا کہنا ہے کہ آن لائن تعلیم "
     "سے وقت اور سفر کے اخراجات کی بچت ہوتی ہے، لیکن اساتذہ سے براہِ راست رابطہ کم ہو جاتا ہے۔ دیہی علاقوں کے طلبہ "
     "انٹرنیٹ کی کمزور سہولت کی وجہ سے سب سے زیادہ متاثر ہوتے ہیں۔ تعلیمی ماہرین تجویز دیتے ہیں کہ جامعات ایک ملا جلا "
     "نظام اپنائیں جس میں نظری مضامین آن لائن اور عملی کام کیمپس میں کرایا جائے۔",
     "آن لائن کلاسز سے وقت اور اخراجات بچتے ہیں مگر اساتذہ سے رابطہ کم ہوتا ہے اور دیہی طلبہ کمزور انٹرنیٹ سے متاثر "
     "ہوتے ہیں۔ ماہرین ملا جلا نظام اپنانے کی تجویز دیتے ہیں۔"),
    ("حالیہ مون سون بارشوں نے جنوبی علاقوں میں بڑے پیمانے پر تباہی مچائی ہے۔ ہزاروں ایکڑ پر کھڑی فصلیں پانی میں ڈوب "
     "گئیں اور سینکڑوں خاندان عارضی کیمپوں میں منتقل ہونے پر مجبور ہو گئے۔ ماہرینِ موسمیات کے مطابق موسمیاتی تبدیلی کی "
     "وجہ سے شدید بارشوں کے واقعات میں اضافہ ہو رہا ہے۔ امدادی ادارے متاثرین کو خوراک اور ادویات فراہم کر رہے ہیں، جبکہ "
     "حکومت نے نقصانات کا تخمینہ لگانے کے لیے سروے شروع کر دیا ہے۔",
     "مون سون بارشوں سے جنوبی علاقوں میں فصلیں تباہ ہوئیں اور سینکڑوں خاندان کیمپوں میں منتقل ہوئے۔ ماہرین اس کی وجہ "
     "موسمیاتی تبدیلی بتاتے ہیں اور حکومت نقصانات کا سروے کر رہی ہے۔"),
    ("کراچی میں ٹریفک کے بڑھتے ہوئے مسائل کے حل کے لیے نئی بس سروس شروع کی گئی ہے۔ ابتدائی طور پر بیس جدید بسیں شہر "
     "کے مصروف راستوں پر چلائی جا رہی ہیں جن میں ایئر کنڈیشنر اور الیکٹرانک کرایہ کارڈ کی سہولت موجود ہے۔ شہریوں نے اس "
     "اقدام کا خیرمقدم کیا ہے، تاہم ان کا مطالبہ ہے کہ بسوں کی تعداد بڑھائی جائے اور مزید علاقوں کو بھی اس سروس سے جوڑا "
     "جائے۔ حکام کا کہنا ہے کہ اگلے سال تک بسوں کی تعداد سو تک پہنچا دی جائے گی۔",
     "کراچی میں ٹریفک کے مسائل کم کرنے کے لیے بیس جدید بسوں کے ساتھ نئی سروس شروع ہوئی ہے۔ شہریوں نے اسے سراہا مگر مزید "
     "بسوں کا مطالبہ کیا، اور حکام اگلے سال تک تعداد سو کرنے کا ارادہ رکھتے ہیں۔"),
    ("دیہی علاقوں کی خواتین چھوٹے کاروبار کے ذریعے اپنے خاندانوں کی آمدنی میں اضافہ کر رہی ہیں۔ ایک غیر سرکاری تنظیم کے "
     "تعاون سے سینکڑوں خواتین نے کڑھائی، دستکاری اور گھریلو کھانوں کے کاروبار شروع کیے ہیں۔ تنظیم انہیں چھوٹے قرضے اور "
     "مارکیٹنگ کی تربیت فراہم کرتی ہے۔ ایک خاتون کاروباری نے بتایا کہ اب وہ اپنی مصنوعات سوشل میڈیا کے ذریعے دوسرے "
     "شہروں تک فروخت کرتی ہیں اور اپنے بچوں کی تعلیم کا خرچ خود اٹھا رہی ہیں۔",
     "دیہی خواتین ایک تنظیم کے قرضوں اور تربیت کی مدد سے کڑھائی، دستکاری اور کھانوں کے چھوٹے کاروبار چلا رہی ہیں۔ وہ سوشل "
     "میڈیا پر مصنوعات بیچ کر خاندان کی آمدنی اور بچوں کی تعلیم میں حصہ ڈال رہی ہیں۔"),
    ("اسلام آباد میں تین روزہ اردو ادبی میلہ اختتام پذیر ہو گیا جس میں ملک بھر سے ادیبوں، شاعروں اور طلبہ نے شرکت کی۔ "
     "میلے میں نئی کتابوں کی رونمائی، مشاعرہ اور اردو زبان کے مستقبل پر مذاکرے منعقد ہوئے۔ مقررین نے کہا کہ نوجوان نسل "
     "میں مطالعے کا رجحان کم ہو رہا ہے، اس لیے اردو ادب کو ڈیجیٹل ذرائع سے عام کرنا ضروری ہے۔ منتظمین نے اعلان کیا کہ "
     "آئندہ سال میلہ لاہور میں منعقد کیا جائے گا۔",
     "اسلام آباد میں تین روزہ اردو ادبی میلے میں کتابوں کی رونمائی، مشاعرہ اور مذاکرے ہوئے۔ مقررین نے نوجوانوں میں مطالعہ "
     "بڑھانے کے لیے اردو ادب کو ڈیجیٹل ذرائع سے پھیلانے پر زور دیا، اور اگلا میلہ لاہور میں ہوگا۔"),
]

SUM_EN = [
    ("Many companies that switched to remote work during the pandemic are now adopting hybrid schedules. Employees "
     "typically spend two or three days a week in the office and work from home on the other days. Surveys show that "
     "most workers value the flexibility and the time saved on commuting, while managers worry about weaker team "
     "communication and the difficulty of training new staff. Some firms are redesigning their offices to focus on "
     "meeting rooms and shared spaces rather than individual desks.",
     "Many companies are moving to hybrid work, with employees splitting the week between home and office. Workers "
     "like the flexibility, but managers worry about communication and training, so some offices are being redesigned "
     "for collaboration."),
    ("Plastic waste is one of the fastest-growing environmental problems. Millions of tonnes of plastic enter rivers "
     "and oceans every year, where they break down into tiny particles called microplastics. These particles have been "
     "found in fish, drinking water and even the air. Several countries have banned single-use plastic bags and straws, "
     "and researchers are developing biodegradable alternatives, but experts say reducing consumption and improving "
     "recycling systems remain the most effective solutions.",
     "Plastic waste pollutes rivers and oceans and breaks into microplastics found in food, water and air. Bans and "
     "biodegradable alternatives help, but experts say cutting consumption and improving recycling work best."),
    ("Scientists say that adults need between seven and nine hours of sleep each night to stay healthy. Lack of sleep "
     "has been linked to poor concentration, weaker immunity, weight gain and a higher risk of heart disease. Experts "
     "recommend keeping a regular sleep schedule, avoiding screens for an hour before bed and limiting caffeine in the "
     "afternoon. They also note that short naps can improve alertness, but long daytime naps may make it harder to fall "
     "asleep at night.",
     "Adults need seven to nine hours of sleep, and too little sleep harms concentration, immunity and heart health. "
     "Experts advise a regular schedule, no screens before bed and less afternoon caffeine, with only short naps."),
    ("Solar panels are becoming common on rooftops in many developing countries. Falling prices and frequent power "
     "cuts have encouraged households and small businesses to install their own systems. In some areas, people can sell "
     "extra electricity back to the national grid. However, the high upfront cost of batteries and a lack of trained "
     "technicians still prevent many low-income families from switching to solar energy.",
     "Cheaper panels and frequent power cuts are driving rooftop solar adoption in developing countries, sometimes with "
     "the option to sell power to the grid. Expensive batteries and a shortage of technicians still hold back "
     "low-income families."),
    ("The city library reopened last month after a two-year renovation. The new building includes a digital media "
     "lab, quiet study rooms and a children's section with interactive learning tools. Library staff say visitor "
     "numbers have doubled since the reopening, especially among teenagers who use the computers and free Wi-Fi. The "
     "library also plans to offer evening classes in coding and photography for adults.",
     "After a two-year renovation, the city library reopened with a media lab, study rooms and a new children's "
     "section, and visits have doubled. It plans evening coding and photography classes for adults."),
    ("Bees play a vital role in food production because they pollinate about a third of the crops humans eat. In "
     "recent decades, bee populations have declined in many parts of the world. Scientists point to several causes, "
     "including pesticide use, loss of wild flowers, disease and climate change. Farmers and gardeners can help by "
     "planting flowering plants, reducing chemical sprays and leaving small areas of land uncultivated.",
     "Bees pollinate about a third of our food crops, but their numbers are falling because of pesticides, habitat "
     "loss, disease and climate change. Planting flowers, using fewer chemicals and leaving wild areas can help."),
    ("More than ten thousand runners took part in the annual city marathon on Sunday. The race raised money for local "
     "hospitals and attracted athletes from over twenty countries. A twenty-four-year-old local runner won the men's "
     "race, while a former national champion won the women's title. Organisers praised the volunteers and said the "
     "event ran smoothly despite the hot weather.",
     "Over ten thousand runners from more than twenty countries joined the charity city marathon, won by a young local "
     "runner and a former national champion. Organisers said it went smoothly despite the heat."),
    ("A new study suggests that teenagers who spend more than four hours a day on their smartphones are more likely to "
     "report anxiety and poor sleep. The researchers surveyed several thousand students and found that late-night "
     "social media use had the strongest effect. They recommend that parents set screen-free times at home and that "
     "schools teach students how to manage their digital habits.",
     "A study found that teens using smartphones over four hours daily, especially social media late at night, report "
     "more anxiety and poor sleep. Researchers suggest screen-free times at home and digital-habits lessons in schools."),
    ("Residents of a crowded neighbourhood have turned an empty plot of land into a community garden. Families grow "
     "vegetables and herbs in small shared beds, and children learn how to care for plants after school. The garden has "
     "also become a meeting place where neighbours exchange recipes and seeds. Local officials are now considering "
     "creating similar gardens in other parts of the city.",
     "Residents converted an empty plot into a community garden where families grow food and children learn gardening, "
     "and it has become a neighbourhood meeting place. Officials are considering more such gardens."),
    ("Hospitals are beginning to use artificial intelligence to help doctors read medical scans. AI systems can "
     "highlight possible signs of disease in X-rays and MRI images within seconds, allowing doctors to focus on the most "
     "urgent cases. Early results show improved accuracy in detecting some cancers. However, experts stress that the "
     "final diagnosis must remain with trained doctors and that patient data must be protected.",
     "Hospitals are using AI to flag signs of disease in scans quickly, helping doctors prioritise and improving some "
     "cancer detection. Experts insist doctors keep the final decision and patient data stays protected."),
]

TR_UR_EN = [
    ("Translate the following Urdu sentence into English: «کل صبح ہم سب پارک میں سیر کے لیے جائیں گے۔»",
     "Tomorrow morning we will all go to the park for a walk."),
    ("درج ذیل جملے کا انگریزی میں ترجمہ کریں: «کتابیں پڑھنے سے انسان کی سوچ وسیع ہوتی ہے۔»",
     "Reading books broadens a person's thinking."),
    ("Translate into English: «میری والدہ ہر روز صبح سویرے چائے بناتی ہیں۔»",
     "My mother makes tea early every morning."),
    ("اس جملے کو انگریزی میں ترجمہ کریں: «بارش کی وجہ سے آج سکول بند ہے۔»",
     "The school is closed today because of the rain."),
    ("Please translate this Urdu text into English: «ہمیں پانی ضائع نہیں کرنا چاہیے کیونکہ یہ ایک قیمتی نعمت ہے۔»",
     "We should not waste water because it is a precious blessing."),
    ("درج ذیل کا انگریزی میں ترجمہ کریں: «وہ ڈاکٹر بننا چاہتی ہے تاکہ غریب لوگوں کا مفت علاج کر سکے۔»",
     "She wants to become a doctor so that she can treat poor people for free."),
    ("Translate to English: «اس شہر کی پرانی عمارتیں تاریخ کی کہانیاں سناتی ہیں۔»",
     "The old buildings of this city tell stories of history."),
    ("انگریزی میں ترجمہ کریں: «میں نے اپنے دوست کو اس کی سالگرہ پر ایک گھڑی تحفے میں دی۔»",
     "I gave my friend a watch as a gift on his birthday."),
    ("Translate this sentence into English: «محنت کے بغیر کامیابی حاصل کرنا مشکل ہے۔»",
     "It is difficult to achieve success without hard work."),
    ("اس اردو جملے کا انگریزی میں ترجمہ کریں: «ٹرین اپنے مقررہ وقت سے آدھا گھنٹہ تاخیر سے پہنچی۔»",
     "The train arrived half an hour later than its scheduled time."),
]

TR_EN_UR = [
    ("Translate the following sentence into Urdu: «The weather is very pleasant today.»",
     "آج موسم بہت خوشگوار ہے۔"),
    ("درج ذیل انگریزی جملے کا اردو میں ترجمہ کریں: «Children should drink milk every day.»",
     "بچوں کو روزانہ دودھ پینا چاہیے۔"),
    ("Translate into Urdu: «My brother works in a bank in Islamabad.»",
     "میرا بھائی اسلام آباد میں ایک بینک میں کام کرتا ہے۔"),
    ("اس جملے کو اردو میں ترجمہ کریں: «Please close the door when you leave the room.»",
     "جب آپ کمرے سے نکلیں تو براہِ کرم دروازہ بند کر دیں۔"),
    ("Please translate this into Urdu: «Exercise keeps the body healthy and the mind fresh.»",
     "ورزش جسم کو صحت مند اور دماغ کو تروتازہ رکھتی ہے۔"),
    ("اردو میں ترجمہ کریں: «We are planning a trip to the northern areas next summer.»",
     "ہم اگلی گرمیوں میں شمالی علاقوں کے سفر کا منصوبہ بنا رہے ہیں۔"),
    ("Translate to Urdu: «The teacher explained the lesson with simple examples.»",
     "استاد نے سبق کو آسان مثالوں کے ساتھ سمجھایا۔"),
    ("درج ذیل کا اردو ترجمہ کریں: «Honesty is the best policy.»",
     "ایمانداری بہترین حکمتِ عملی ہے۔"),
    ("Translate this sentence into Urdu: «The market is closed on Sundays.»",
     "بازار اتوار کے دن بند رہتا ہے۔"),
    ("اس انگریزی جملے کو اردو میں ترجمہ کریں: «She finished her homework before dinner.»",
     "اس نے رات کے کھانے سے پہلے اپنا ہوم ورک مکمل کر لیا۔"),
]

SUM_UR_PROMPT = "درج ذیل متن کا دو جملوں میں خلاصہ لکھیں:\n\n{text}"
SUM_EN_PROMPT = "Summarize the following text in two sentences:\n\n{text}"


def rows():
    def lang_of_instruction(p):
        # translation instructions are written in either language; detect from the first characters
        return "ur" if any("؀" <= c <= "ۿ" for c in p.split("«")[0]) else "en"

    for i, (p, ref, op) in enumerate(QA_UR, 1):
        yield dict(id=f"qa_ur_{i:02d}", task="qa", lang="ur", expected_lang="ur", prompt=p, reference=ref, open=op)
    for i, (p, ref, op) in enumerate(QA_EN, 1):
        yield dict(id=f"qa_en_{i:02d}", task="qa", lang="en", expected_lang="en", prompt=p, reference=ref, open=op)
    for i, (t, ref) in enumerate(SUM_UR, 1):
        yield dict(id=f"sum_ur_{i:02d}", task="summarization", lang="ur", expected_lang="ur",
                   prompt=SUM_UR_PROMPT.format(text=t), reference=ref, open=False)
    for i, (t, ref) in enumerate(SUM_EN, 1):
        yield dict(id=f"sum_en_{i:02d}", task="summarization", lang="en", expected_lang="en",
                   prompt=SUM_EN_PROMPT.format(text=t), reference=ref, open=False)
    for i, (p, ref) in enumerate(TR_UR_EN, 1):
        yield dict(id=f"tr_ur2en_{i:02d}", task="translation", lang=lang_of_instruction(p), expected_lang="en",
                   prompt=p, reference=ref, open=False)
    for i, (p, ref) in enumerate(TR_EN_UR, 1):
        yield dict(id=f"tr_en2ur_{i:02d}", task="translation", lang=lang_of_instruction(p), expected_lang="ur",
                   prompt=p, reference=ref, open=False)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} prompts -> {OUT}")
