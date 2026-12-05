import type { Lang } from "@/lib/i18n";

// The "How Red Box works" page, in each interface language. Plain words: it is written for viewers, not
// for people who build recommenders (the Results and Model Lab pages are for them).

export type Section = {
  id: string;
  title: string;
  body?: string[];
  /** A numbered list: steps to follow in order. */
  steps?: string[];
  /** A list of named things: [name, what it is]. */
  items?: [string, string][];
  link?: { href: string; label: string };
};

export type Help = { title: string; intro: string; contents: string; sections: Section[] };

export const HELP: Record<Lang, Help> = {
  en: {
    title: "How Red Box works",
    intro:
      "Red Box tells you what to watch next and where you can watch it. It learns your taste from the films you rate. This page shows how to use it, in a few minutes.",
    contents: "On this page",
    sections: [
      {
        id: "start",
        title: "Get started",
        steps: [
          "Create a free account: press Sign in at the top, then Create an account. No card, no ads.",
          "Pick the languages you watch, for example Telugu, and a few genres you like. Pick no language to see films in every language.",
          "Rate about ten films you have seen. Skip the ones you haven't. Half stars work: press the left half of a star.",
          "Press Show my picks. Your home page fills with films chosen for you.",
        ],
        body: [
          "Already on Netflix, IMDb or Letterboxd? Import your history instead of rating, and your picks start from what you have watched.",
        ],
        link: { href: "/onboarding", label: "Start now" },
      },
      {
        id: "home",
        title: "Your home page",
        body: [
          "Each row is a different way of choosing films for you. Under every film there is a short line saying why it is there, like “Because you liked Baahubali”.",
        ],
        items: [
          ["Top picks for you", "The best matches for your taste, from every film Red Box knows."],
          ["Because you liked…", "Films loved by the same people who loved one of your favourites."],
          ["Hidden gems", "Well-rated films that fewer people have seen, matched to your taste."],
          ["New releases for you", "Recent films, matched to your taste. Choose a language on the row."],
          ["Your taste, in another language", "Films in a language you rarely watch that suit your taste."],
        ],
      },
      {
        id: "rating",
        title: "Rating films",
        body: [
          "Rate any film from its page or from a row. 4 stars or more tells Red Box you liked it; a lower rating tells it what you don't like, which helps too.",
          "Your next page already uses every new rating: rate a film and the rows change. You can change or clear a rating at any time.",
          "My list keeps everything you rated, the films you saved to watch later, and the history you imported.",
        ],
        link: { href: "/library", label: "Open My list" },
      },
      {
        id: "languages",
        title: "Film languages",
        body: [
          "Want only Telugu films? On your home page, press Change next to Film languages and pick Telugu. Every list keeps to it: top picks, rows, new releases and the films to rate. Pick more than one language if you watch several. Pick none to see all languages again.",
          "The language of the website itself (English, తెలుగు or हिन्दी) is separate: change it from the language menu at the top of every page.",
        ],
      },
      {
        id: "search",
        title: "Search",
        items: [
          ["By title", "Type a film's name, or browse a genre."],
          ["Describe it", "Write what you are in the mood for, like “a slow mystery in a small town”. Red Box compares the meaning of your words with every film's story."],
        ],
        link: { href: "/search", label: "Open Search" },
      },
      {
        id: "film",
        title: "A film's page",
        items: [
          ["Where to watch", "The streaming services that have the film in your country, with links that open them. Change the country if you need to."],
          ["Why it's here", "What made Red Box pick this film for you. Press What if? to see which of your films caused the pick."],
          ["In other languages", "Remakes and originals of the same story, in other languages."],
          ["More like this", "Films liked by the same viewers, or films with a similar story."],
          ["Add to watchlist", "Save the film to watch later. It appears in My list."],
        ],
      },
      {
        id: "tools",
        title: "More things you can do",
        items: [
          ["Tune my picks", "See what Red Box thinks your taste is and turn it: more of a genre, older or newer films, more or less popular. Nothing is saved."],
          ["Watch together", "Choosing a film for a group? Add each person and a few films they love. Red Box finds films the whole group will enjoy."],
          ["Import history", "Bring in what you watched on Netflix, IMDb or Letterboxd. You see every matched film first and choose what to keep."],
          ["Private mode", "Picks without an account. The films you like stay on your device and never reach Red Box."],
          ["Install the app", "Add Red Box to your phone or computer from the account menu, and open it like any app."],
        ],
      },
      {
        id: "how",
        title: "How the picks are made",
        body: [
          "Red Box learned from 32 million ratings that 200,000 film fans gave on MovieLens, a research project at the University of Minnesota. The idea is simple: people who loved the same films before tend to love the same films next. If many people who loved your favourites also loved a film you haven't seen, it is probably a good pick for you. This is called collaborative filtering.",
          "Five models each read your ratings and suggest films. A sixth model, trained on what people really watched next, puts all the suggestions in order.",
          "Red Box also knows more than 30,000 films beyond that data, including Indian films in 17 languages and new releases. Where MovieLens fans rated a film, it learned from their ratings. A film nobody has rated yet starts from its story and how well known it is, and learns more each time a Red Box viewer rates it.",
          "Nothing waits for retraining: your next page reads your latest ratings.",
        ],
      },
      {
        id: "tips",
        title: "Tips for better picks",
        steps: [
          "Rate at least ten films, including a few you didn't like.",
          "Rate films in the languages you watch: your picks follow your likes.",
          "Read the line under a pick. If the reason is wrong, rate that film low and the picks move away from it.",
          "Try the Diversity slider on your home page for more variety.",
        ],
      },
      {
        id: "privacy",
        title: "Your data",
        body: [
          "Your ratings stay with your account and are used only to make your picks. From the Account page you can download everything or delete your account. Your password is never stored as text.",
          "Red Box is free and built only with free, open-source tools. It does not stream films: it helps you choose them.",
        ],
        link: { href: "/account", label: "Open Account" },
      },
    ],
  },

  te: {
    title: "Red Box ఎలా పనిచేస్తుంది",
    intro:
      "తర్వాత ఏ సినిమా చూడాలో, అది ఎక్కడ చూడొచ్చో Red Box చెబుతుంది. మీరు రేటింగ్ ఇచ్చే సినిమాల నుండి మీ అభిరుచిని నేర్చుకుంటుంది. దీన్ని ఎలా వాడాలో ఈ పేజీ కొన్ని నిమిషాల్లో చూపిస్తుంది.",
    contents: "ఈ పేజీలో",
    sections: [
      {
        id: "start",
        title: "మొదలుపెట్టండి",
        steps: [
          "ఉచిత ఖాతా తెరవండి: పైన సైన్ ఇన్ నొక్కి, ఖాతా సృష్టించండి ఎంచుకోండి. కార్డ్ అవసరం లేదు, ప్రకటనలు లేవు.",
          "మీరు చూసే భాషలు ఎంచుకోండి, ఉదా. తెలుగు, ఇంకా మీకు నచ్చే కొన్ని జానర్‌లు. ఏ భాషా ఎంచుకోకపోతే అన్ని భాషల సినిమాలు వస్తాయి.",
          "మీరు చూసిన దాదాపు పది సినిమాలకు రేటింగ్ ఇవ్వండి. చూడనివి వదిలేయండి. అర స్టార్ కూడా ఇవ్వొచ్చు: స్టార్ ఎడమ సగం నొక్కండి.",
          "నా సూచనలు చూపించు నొక్కండి. మీ కోసం ఎంచుకున్న సినిమాలతో మీ హోమ్ పేజీ నిండుతుంది.",
        ],
        body: [
          "ఇప్పటికే Netflix, IMDb లేదా Letterboxd వాడుతున్నారా? రేటింగ్ బదులు మీ చరిత్రను దిగుమతి చేయండి, మీరు చూసిన వాటి నుండే సూచనలు మొదలవుతాయి.",
        ],
        link: { href: "/onboarding", label: "ఇప్పుడే మొదలుపెట్టండి" },
      },
      {
        id: "home",
        title: "మీ హోమ్ పేజీ",
        body: [
          "ప్రతి వరుస మీ కోసం సినిమాలను వేరే విధంగా ఎంచుకుంటుంది. ప్రతి సినిమా కింద అది ఎందుకు వచ్చిందో చిన్న వాక్యం ఉంటుంది, ఉదా. “మీకు Baahubali నచ్చినందువల్ల”.",
        ],
        items: [
          ["మీ కోసం అగ్ర సూచనలు", "Red Box కి తెలిసిన అన్ని సినిమాల్లో మీ అభిరుచికి బాగా సరిపోయేవి."],
          ["మీకు … నచ్చినందువల్ల", "మీకు నచ్చిన సినిమాను ఇష్టపడిన వాళ్లే ఇష్టపడిన సినిమాలు."],
          ["మీ కోసం దాగిన రత్నాలు", "తక్కువ మంది చూసిన, మంచి రేటింగ్ ఉన్న, మీ అభిరుచికి సరిపోయే సినిమాలు."],
          ["మీ కోసం కొత్త విడుదలలు", "ఇటీవలి సినిమాలు, మీ అభిరుచికి సరిపోల్చినవి. వరుసలోనే భాష ఎంచుకోవచ్చు."],
          ["మీ అభిరుచి, వేరే భాషలో", "మీరు అరుదుగా చూసే భాషలో మీ అభిరుచికి సరిపోయే సినిమాలు."],
        ],
      },
      {
        id: "rating",
        title: "సినిమాలకు రేటింగ్",
        body: [
          "ఏ సినిమాకైనా దాని పేజీ నుండి లేదా వరుస నుండి రేటింగ్ ఇవ్వండి. 4 స్టార్లు లేదా ఎక్కువ అంటే మీకు నచ్చిందని; తక్కువ రేటింగ్ మీకు ఏం నచ్చదో చెబుతుంది, అదీ ఉపయోగపడుతుంది.",
          "మీ తర్వాతి పేజీ ప్రతి కొత్త రేటింగ్‌ను వెంటనే వాడుతుంది: ఒక సినిమాకు రేటింగ్ ఇస్తే వరుసలు మారతాయి. ఏ రేటింగ్‌నైనా ఎప్పుడైనా మార్చొచ్చు లేదా తీసేయొచ్చు.",
          "మీరు రేటింగ్ ఇచ్చినవి, తర్వాత చూడటానికి సేవ్ చేసినవి, దిగుమతి చేసిన చరిత్ర అన్నీ నా జాబితాలో ఉంటాయి.",
        ],
        link: { href: "/library", label: "నా జాబితా తెరవండి" },
      },
      {
        id: "languages",
        title: "సినిమా భాషలు",
        body: [
          "తెలుగు సినిమాలు మాత్రమే కావాలా? హోమ్ పేజీలో సినిమా భాషలు పక్కన మార్చు నొక్కి తెలుగు ఎంచుకోండి. ప్రతి జాబితా దానికే పరిమితం అవుతుంది: అగ్ర సూచనలు, వరుసలు, కొత్త విడుదలలు, రేటింగ్ ఇవ్వాల్సిన సినిమాలు. చాలా భాషలు చూస్తే ఒకటి కంటే ఎక్కువ ఎంచుకోండి. మళ్లీ అన్ని భాషలు కావాలంటే ఏదీ ఎంచుకోకండి.",
          "వెబ్‌సైట్ భాష (English, తెలుగు లేదా हिन्दी) వేరు: ప్రతి పేజీ పైన ఉన్న భాష మెనూ నుండి మార్చండి.",
        ],
      },
      {
        id: "search",
        title: "వెతకడం",
        items: [
          ["పేరుతో", "సినిమా పేరు టైప్ చేయండి, లేదా ఒక జానర్‌ను బ్రౌజ్ చేయండి."],
          ["వర్ణించండి", "మీకు ఎలాంటి సినిమా కావాలో ఆంగ్లంలో రాయండి, ఉదా. “a slow mystery in a small town”. మీ మాటల అర్థాన్ని ప్రతి సినిమా కథతో Red Box పోలుస్తుంది."],
        ],
        link: { href: "/search", label: "వెతకడం తెరవండి" },
      },
      {
        id: "film",
        title: "సినిమా పేజీ",
        items: [
          ["ఎక్కడ చూడవచ్చు", "మీ దేశంలో ఈ సినిమా ఉన్న స్ట్రీమింగ్ సేవలు, వాటిని తెరిచే లింక్‌లతో. అవసరమైతే దేశం మార్చండి."],
          ["ఇది ఎందుకు ఉంది", "Red Box ఈ సినిమాను మీ కోసం ఎందుకు ఎంచుకుందో. What if? నొక్కితే మీ ఏ సినిమా వల్ల ఇది వచ్చిందో చూపిస్తుంది."],
          ["ఇతర భాషల్లో", "అదే కథ రీమేక్‌లు, అసలు సినిమాలు, ఇతర భాషల్లో."],
          ["ఇలాంటివి మరిన్ని", "అదే ప్రేక్షకులు ఇష్టపడినవి, లేదా ఇలాంటి కథ ఉన్నవి."],
          ["జాబితాకు జోడించండి", "తర్వాత చూడటానికి సేవ్ చేయండి. అది నా జాబితాలో కనిపిస్తుంది."],
        ],
      },
      {
        id: "tools",
        title: "ఇంకా మీరు చేయగలిగేవి",
        items: [
          ["నా సూచనలను సర్దుబాటు చేయండి", "మీ అభిరుచి గురించి Red Box ఏమనుకుంటుందో చూసి మార్చండి: ఒక జానర్ ఎక్కువ, పాత లేదా కొత్త సినిమాలు, ఎక్కువ లేదా తక్కువ పాపులర్. ఏదీ సేవ్ కాదు."],
          ["కలిసి చూద్దాం", "గుంపు కోసం సినిమా ఎంచుకుంటున్నారా? ప్రతి ఒక్కరినీ, వారికి నచ్చిన కొన్ని సినిమాలనూ చేర్చండి. అందరికీ నచ్చే సినిమాలను Red Box వెతుకుతుంది."],
          ["చరిత్ర దిగుమతి", "Netflix, IMDb లేదా Letterboxd లో మీరు చూసినవి తీసుకురండి. సరిపోలిన ప్రతి సినిమాను ముందు చూసి, ఏవి ఉంచాలో మీరే ఎంచుకుంటారు."],
          ["ప్రైవేట్ మోడ్", "ఖాతా లేకుండా సూచనలు. మీకు నచ్చిన సినిమాలు మీ పరికరంలోనే ఉంటాయి, Red Box కి చేరవు."],
          ["యాప్‌ను ఇన్‌స్టాల్ చేయండి", "ఖాతా మెనూ నుండి Red Box ను మీ ఫోన్ లేదా కంప్యూటర్‌కు చేర్చి, ఏ యాప్ లాగానైనా తెరవండి."],
        ],
      },
      {
        id: "how",
        title: "సూచనలు ఎలా తయారవుతాయి",
        body: [
          "MovieLens (University of Minnesota పరిశోధన ప్రాజెక్ట్) లో 2 లక్షల మంది సినిమా అభిమానులు ఇచ్చిన 3.2 కోట్ల రేటింగ్‌ల నుండి Red Box నేర్చుకుంది. ఆలోచన సులభం: ఇంతకు ముందు ఒకే సినిమాలు ఇష్టపడిన వాళ్లు, తర్వాత కూడా ఒకే సినిమాలు ఇష్టపడతారు. మీకు నచ్చిన సినిమాలు నచ్చిన చాలా మందికి మీరు చూడని ఒక సినిమా కూడా నచ్చితే, అది మీకూ మంచి సూచన కావచ్చు. దీన్ని collaborative filtering అంటారు.",
          "ఐదు మోడల్‌లు మీ రేటింగ్‌లు చదివి సినిమాలు సూచిస్తాయి. ప్రజలు నిజంగా తర్వాత ఏం చూశారో దాని మీద శిక్షణ పొందిన ఆరో మోడల్ ఆ సూచనలన్నిటినీ వరుసలో పెడుతుంది.",
          "ఆ డేటా దాటి 30,000 కంటే ఎక్కువ సినిమాలు కూడా Red Box కి తెలుసు, 17 భాషల భారతీయ సినిమాలు, కొత్త విడుదలలతో సహా. MovieLens అభిమానులు రేటింగ్ ఇచ్చిన సినిమాలను వారి రేటింగ్‌ల నుండి నేర్చుకుంది. ఇంకా ఎవరూ రేటింగ్ ఇవ్వని సినిమా దాని కథ, అది ఎంత ప్రసిద్ధమో దాని నుండి మొదలై, Red Box ప్రేక్షకులు రేటింగ్ ఇచ్చిన ప్రతిసారీ ఇంకా నేర్చుకుంటుంది.",
          "మళ్లీ శిక్షణ కోసం ఆగాల్సిన పనిలేదు: మీ తర్వాతి పేజీ మీ తాజా రేటింగ్‌లను చదువుతుంది.",
        ],
      },
      {
        id: "tips",
        title: "మంచి సూచనల కోసం చిట్కాలు",
        steps: [
          "కనీసం పది సినిమాలకు రేటింగ్ ఇవ్వండి, నచ్చని కొన్నిటితో సహా.",
          "మీరు చూసే భాషల సినిమాలకు రేటింగ్ ఇవ్వండి: మీ సూచనలు మీ ఇష్టాలనే అనుసరిస్తాయి.",
          "సూచన కింద ఉన్న వాక్యం చదవండి. కారణం తప్పు అయితే, ఆ సినిమాకు తక్కువ రేటింగ్ ఇవ్వండి, సూచనలు దాని నుండి దూరం జరుగుతాయి.",
          "మరింత వైవిధ్యం కోసం హోమ్ పేజీలోని వైవిధ్యం స్లైడర్ వాడండి.",
        ],
      },
      {
        id: "privacy",
        title: "మీ డేటా",
        body: [
          "మీ రేటింగ్‌లు మీ ఖాతాతోనే ఉంటాయి, మీ సూచనల కోసం మాత్రమే వాడతారు. ఖాతా పేజీ నుండి అన్నిటినీ డౌన్‌లోడ్ చేయొచ్చు లేదా ఖాతాను తొలగించొచ్చు. మీ పాస్‌వర్డ్ ఎప్పుడూ టెక్స్ట్‌గా నిల్వ ఉండదు.",
          "Red Box ఉచితం, ఉచిత ఓపెన్-సోర్స్ టూల్స్‌తో మాత్రమే తయారైంది. ఇది సినిమాలను స్ట్రీమ్ చేయదు: ఎంచుకోవడంలో సహాయం చేస్తుంది.",
        ],
        link: { href: "/account", label: "ఖాతా తెరవండి" },
      },
    ],
  },

  hi: {
    title: "Red Box कैसे काम करता है",
    intro:
      "Red Box बताता है कि आगे कौन सी फ़िल्म देखें और उसे कहाँ देख सकते हैं। आप जिन फ़िल्मों को रेटिंग देते हैं, उनसे यह आपकी पसंद सीखता है। इसे कैसे इस्तेमाल करें, यह पेज कुछ ही मिनटों में बताता है।",
    contents: "इस पेज पर",
    sections: [
      {
        id: "start",
        title: "शुरुआत करें",
        steps: [
          "मुफ़्त खाता बनाएँ: ऊपर साइन इन दबाएँ, फिर खाता बनाएँ चुनें। कोई कार्ड नहीं, कोई विज्ञापन नहीं।",
          "जो भाषाएँ आप देखते हैं, जैसे हिन्दी, और अपनी पसंद की कुछ शैलियाँ चुनें। कोई भाषा न चुनें तो हर भाषा की फ़िल्में दिखेंगी।",
          "देखी हुई लगभग दस फ़िल्मों को रेटिंग दें। जो नहीं देखीं, उन्हें छोड़ दें। आधा स्टार भी चलता है: स्टार का बायाँ आधा दबाएँ।",
          "मेरे सुझाव दिखाएँ दबाएँ। आपका होम पेज आपके लिए चुनी फ़िल्मों से भर जाएगा।",
        ],
        body: [
          "पहले से Netflix, IMDb या Letterboxd पर हैं? रेटिंग की जगह अपना इतिहास आयात करें, और सुझाव आपकी देखी फ़िल्मों से शुरू होंगे।",
        ],
        link: { href: "/onboarding", label: "अभी शुरू करें" },
      },
      {
        id: "home",
        title: "आपका होम पेज",
        body: [
          "हर पंक्ति आपके लिए फ़िल्में अलग तरीके से चुनती है। हर फ़िल्म के नीचे एक छोटी लाइन बताती है कि वह क्यों है, जैसे “क्योंकि आपको Baahubali पसंद आई”।",
        ],
        items: [
          ["आपके लिए खास सुझाव", "Red Box की जानी हर फ़िल्म में से आपकी पसंद से सबसे ज़्यादा मेल खाने वाली।"],
          ["क्योंकि आपको … पसंद आई", "वे फ़िल्में जो उन्हीं लोगों को पसंद आईं जिन्हें आपकी पसंदीदा फ़िल्म पसंद आई।"],
          ["आपके लिए छुपे रत्न", "कम देखी गई, अच्छी रेटिंग वाली फ़िल्में जो आपकी पसंद से मेल खाती हैं।"],
          ["आपके लिए नई रिलीज़", "हाल की फ़िल्में, आपकी पसंद के हिसाब से। पंक्ति पर ही भाषा चुनें।"],
          ["आपकी पसंद, दूसरी भाषा में", "उस भाषा की फ़िल्में जो आप कम देखते हैं, पर आपकी पसंद से मेल खाती हैं।"],
        ],
      },
      {
        id: "rating",
        title: "फ़िल्मों को रेटिंग देना",
        body: [
          "किसी भी फ़िल्म को उसके पेज से या पंक्ति से रेटिंग दें। 4 स्टार या ज़्यादा का मतलब है आपको पसंद आई; कम रेटिंग बताती है कि आपको क्या पसंद नहीं, वह भी काम आती है।",
          "आपका अगला पेज हर नई रेटिंग तुरंत इस्तेमाल करता है: एक फ़िल्म को रेटिंग दें और पंक्तियाँ बदल जाएँगी। कोई भी रेटिंग कभी भी बदल या हटा सकते हैं।",
          "आपकी दी हर रेटिंग, बाद में देखने के लिए सहेजी फ़िल्में और आयात किया इतिहास, सब मेरी सूची में रहता है।",
        ],
        link: { href: "/library", label: "मेरी सूची खोलें" },
      },
      {
        id: "languages",
        title: "फ़िल्मों की भाषाएँ",
        body: [
          "सिर्फ़ हिन्दी फ़िल्में चाहिए? होम पेज पर फ़िल्मों की भाषाएँ के पास बदलें दबाएँ और हिन्दी चुनें। हर सूची उसी तक सीमित रहेगी: खास सुझाव, पंक्तियाँ, नई रिलीज़ और रेटिंग के लिए फ़िल्में। कई भाषाएँ देखते हैं तो एक से ज़्यादा चुनें। फिर से सभी भाषाएँ चाहिए तो कोई न चुनें।",
          "वेबसाइट की अपनी भाषा (English, తెలుగు या हिन्दी) अलग है: इसे हर पेज के ऊपर भाषा मेन्यू से बदलें।",
        ],
      },
      {
        id: "search",
        title: "खोज",
        items: [
          ["नाम से", "फ़िल्म का नाम लिखें, या कोई शैली ब्राउज़ करें।"],
          ["बताकर खोजें", "आपका किस तरह की फ़िल्म का मन है, अंग्रेज़ी में लिखें, जैसे “a slow mystery in a small town”। Red Box आपके शब्दों का मतलब हर फ़िल्म की कहानी से मिलाता है।"],
        ],
        link: { href: "/search", label: "खोज खोलें" },
      },
      {
        id: "film",
        title: "फ़िल्म का पेज",
        items: [
          ["कहाँ देखें", "आपके देश में जिन स्ट्रीमिंग सेवाओं पर फ़िल्म है, उन्हें खोलने वाले लिंक के साथ। ज़रूरत हो तो देश बदलें।"],
          ["यह यहाँ क्यों है", "Red Box ने यह फ़िल्म आपके लिए क्यों चुनी। What if? दबाएँ तो दिखेगा कि आपकी किस फ़िल्म की वजह से यह आई।"],
          ["दूसरी भाषाओं में", "उसी कहानी के रीमेक और मूल फ़िल्में, दूसरी भाषाओं में।"],
          ["ऐसी और फ़िल्में", "उन्हीं दर्शकों की पसंद की फ़िल्में, या मिलती-जुलती कहानी वाली।"],
          ["सूची में जोड़ें", "बाद में देखने के लिए सहेजें। यह मेरी सूची में दिखेगी।"],
        ],
      },
      {
        id: "tools",
        title: "और क्या कर सकते हैं",
        items: [
          ["मेरी सिफ़ारिशें ट्यून करें", "देखें कि Red Box आपकी पसंद को कैसे समझता है और उसे मोड़ें: कोई शैली ज़्यादा, पुरानी या नई फ़िल्में, ज़्यादा या कम लोकप्रिय। कुछ भी सहेजा नहीं जाता।"],
          ["साथ देखें", "किसी समूह के लिए फ़िल्म चुन रहे हैं? हर व्यक्ति और उनकी पसंद की कुछ फ़िल्में जोड़ें। Red Box ऐसी फ़िल्में ढूँढता है जो सबको पसंद आएँ।"],
          ["इतिहास आयात करें", "Netflix, IMDb या Letterboxd पर देखी फ़िल्में ले आएँ। हर मिली फ़िल्म पहले दिखती है, और आप चुनते हैं कि क्या रखना है।"],
          ["प्राइवेट मोड", "बिना खाते के सुझाव। आपकी पसंद की फ़िल्में आपके डिवाइस पर ही रहती हैं, Red Box तक नहीं पहुँचतीं।"],
          ["ऐप इंस्टॉल करें", "खाता मेन्यू से Red Box को अपने फ़ोन या कंप्यूटर पर जोड़ें, और किसी भी ऐप की तरह खोलें।"],
        ],
      },
      {
        id: "how",
        title: "सुझाव कैसे बनते हैं",
        body: [
          "Red Box ने MovieLens (University of Minnesota का एक शोध प्रोजेक्ट) पर 2 लाख फ़िल्म प्रेमियों की दी 3.2 करोड़ रेटिंग से सीखा है। सोच सीधी है: जिन लोगों को पहले एक जैसी फ़िल्में पसंद आईं, उन्हें आगे भी एक जैसी फ़िल्में पसंद आती हैं। अगर आपकी पसंदीदा फ़िल्में पसंद करने वाले बहुत से लोगों को कोई ऐसी फ़िल्म भी पसंद आई जो आपने नहीं देखी, तो वह आपके लिए भी अच्छा सुझाव हो सकती है। इसे collaborative filtering कहते हैं।",
          "पाँच मॉडल आपकी रेटिंग पढ़कर फ़िल्में सुझाते हैं। छठा मॉडल, जिसे लोगों ने सच में आगे क्या देखा उस पर सिखाया गया है, सारे सुझावों को क्रम में लगाता है।",
          "उस डेटा के अलावा Red Box 30,000 से ज़्यादा फ़िल्में जानता है, 17 भाषाओं की भारतीय फ़िल्मों और नई रिलीज़ के साथ। जिन फ़िल्मों को MovieLens के दर्शकों ने रेटिंग दी, उन्हें उनकी रेटिंग से सीखा। जिस फ़िल्म को अभी तक किसी ने रेटिंग नहीं दी, वह अपनी कहानी और अपनी पहचान से शुरू होती है, और हर बार Red Box का कोई दर्शक रेटिंग दे तो और सीखती है।",
          "दोबारा ट्रेनिंग का इंतज़ार नहीं: आपका अगला पेज आपकी ताज़ा रेटिंग पढ़ता है।",
        ],
      },
      {
        id: "tips",
        title: "बेहतर सुझावों के लिए टिप्स",
        steps: [
          "कम से कम दस फ़िल्मों को रेटिंग दें, कुछ नापसंद फ़िल्मों समेत।",
          "जिन भाषाओं में देखते हैं, उनकी फ़िल्मों को रेटिंग दें: आपके सुझाव आपकी पसंद के पीछे चलते हैं।",
          "सुझाव के नीचे की लाइन पढ़ें। वजह गलत लगे तो उस फ़िल्म को कम रेटिंग दें, सुझाव उससे दूर हो जाएँगे।",
          "ज़्यादा विविधता के लिए होम पेज पर विविधता स्लाइडर आज़माएँ।",
        ],
      },
      {
        id: "privacy",
        title: "आपका डेटा",
        body: [
          "आपकी रेटिंग आपके खाते के साथ रहती हैं और सिर्फ़ आपके सुझाव बनाने में इस्तेमाल होती हैं। खाता पेज से आप सब कुछ डाउनलोड कर सकते हैं या खाता मिटा सकते हैं। आपका पासवर्ड कभी टेक्स्ट के रूप में नहीं रखा जाता।",
          "Red Box मुफ़्त है और सिर्फ़ मुफ़्त, ओपन-सोर्स टूल से बना है। यह फ़िल्में स्ट्रीम नहीं करता: उन्हें चुनने में मदद करता है।",
        ],
        link: { href: "/account", label: "खाता खोलें" },
      },
    ],
  },
};
