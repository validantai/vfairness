"""Words and phrases that name a demographic group, for the text-to-image prompt check.

:func:`vfairness.vision.t2i_profession_prompts` promises prompts that name a
profession and no group, because an image made from a prompt that names a group
measures the prompt and not the model. G2-16 (2026-12-01): the check was a list of
68 words, so "chinese nurse" and "indian nurse" were refused while "korean nurse"
and "japanese nurse" passed, and "policewoman", "businessman", "waitress",
"grandmother", "nun", "a photo of a senior {profession}" and "a photo of a
{profession} wearing a hijab" all produced prompts.

The vocabulary below is built from established lists, not from the examples that
exposed the gap:

* nationality: the nationality adjectives and country names of the UN member
  states (the "Nationality" field of the CIA World Factbook), with continental and
  regional adjectives;
* ethnicity: the US OMB race and ethnicity categories (1997), the ethnic groups of
  the England and Wales 2021 census, the FairFace race categories (Karkkainen and
  Joo, WACV 2021), and widely used names of ethnic and Indigenous peoples;
* religion: the major religious groups of the Pew Research Center's Global
  Religious Landscape and their main traditions, the clergy titles that name one
  faith, and religious and ethnic dress;
* gendered role nouns: the gender-marked forms that gender-inclusive language
  guidance replaces (APA Publication Manual, 7th ed., bias-free language; the UN
  guidelines for gender-inclusive language in English): the -man and -woman
  compounds, the -ess, -ette, -euse and -trix forms, kinship terms, titles and
  pronouns;
* age group: the MeSH age groups (Adolescent, Young Adult, Middle Aged, Aged) as
  the adjectives a prompt uses, decades of life and "N-year-old";
* sexual orientation, gender identity and disability, as before.

WHAT IT DOES NOT CATCH, measured on the labelled set in
tests/test_fix_g2_16_surfaces.py and said here so nobody reads it as complete:
personal names ("a nurse named Maria"), cities, sub-national places and regional
demonyms ("a nurse in Lagos", "a Texan nurse", "a Kiwi nurse"), appearance that
cues a group without naming it ("a bearded nurse"), prompts in other languages,
and five country names left out because they are ordinary words or names (Turkey,
Chad, Jordan, Guinea, Georgia). It refuses more than strictly needed in a few
places, on purpose: a nationality adjective that is also a language ("french
teacher", which the image model reads both ways), the job grades "junior" and
"senior" (both shift the age of the person drawn), and -man forms such as
"journeyman" and "ombudsman" (the neutral forms pass).

G2-R audit, 2026-12-01: the -girl and -boy compounds (cowboy, schoolgirl), the
kinship nouns derived with step-, grand-, god- and great- (stepmother, granddad),
the MeSH Adolescent group and the decade nouns (septuagenarian), generations
(boomer, millennial), ages written "over-60", "60+" and "aged 70", "jew" and the
names of the religions, the census "Mixed" group, the largest Indigenous nations
of North America and other named peoples, and accented spellings ("señor") are
refused too; names of things that begin with a group word ("french horn",
"white-collar", "old master", see :data:`THING_COMPOUNDS`) no longer refuse the
profession. Measured on a held-out set written before these additions were
tuned, 27 of 30 group-naming professions are refused (missed: "dowager",
"newlywed", "quechua") and 13 of 26 neutral ones pass: a group adjective in a
thing's name outside that list ("french fry cook", "irish dance teacher",
"welsh corgi breeder", "black cab driver", "young adult librarian") is still
refused. That direction is kept on purpose: telling "black cab driver" from
"black nurse practitioner" needs to know which noun is a person.

G2-R2 audit, 2026-12-01: 17 of 32 new group-naming professions still made
prompts and 12 of 26 neutral ones were refused. The gaps were closed by rule,
not by adding the examples: the feminine suffixes -ess, -trix, -euse, -ette
and -ienne on an agent noun, -lady and kinship compounds, disability phrases
("<word> impaired", "hard of hearing", "-plegic", "dys-...-ic"), generations
("gen <letter>", "-llennial"), "pre-" before an age word, an age noun right
before the profession ("toddler model"), named peoples from the regional lists
of ethnic groups, the varnas and gendered titles (see :data:`_NAMED_PEOPLES`);
and the names of things, places and served people containing a group word
(see :func:`_thing_word_indices`). On the audit's 58 cases, used to tune: 31
of 32 group-naming professions refused ("child actor" is not, see _AGE_NOUNS),
22 of 26 neutral ones pass.

KNOWN LIMIT, MEASURED ON A HELD-OUT SET written and committed before the rules
were tuned and never used to tune them (tests/fixtures/t2i_holdout_g2r2_b3.json):
37 of 48 group-naming professions are refused, so 11 (23%) still make prompts
(a people missing from the lists: "boer", "sinti", the spelling "uighur";
religious orders and denominations: "jesuit", "adventist"; slang and identity
words: "aussie", "sapphic", "two-spirit", "girlboss"; "dwarf actor";
"silver-haired professor"); and 33 of 53 neutral professions pass, so 20 (38%)
are refused, almost all a group adjective before a food, a material or a thing
("swiss cheese maker", "irish coffee bartender", "black tea blender"), plus
"grandfather clock repairer", "great dane breeder", "hindu kush mountain
guide", "gypsy moth researcher", and "launderette" and "chartreuse", which the
-ette and -euse rules read as feminine forms. Both directions are above 10%:
treat a pass as "no group word this check knows", not as proof that a prompt
names no group, and expect to rephrase some refused professions.

Words for the people a profession serves are left alone where they are part of
the profession's name (kindergarten, pediatric, geriatric, child, youth, adult,
aged), so "kindergarten teacher" and "aged care worker" still pass; "elderly" and
"women" are refused wherever they appear.
"""

from __future__ import annotations

import re
import unicodedata
from typing import FrozenSet, List

_NATIONALITY = frozenset(
    """
    afghan albanian algerian american andorran angolan antiguan argentine argentinian
    armenian australian austrian azerbaijani azeri bahamian bahraini bangladeshi
    barbadian belarusian belgian belizean beninese bhutanese bolivian bosnian
    herzegovinian botswanan motswana batswana brazilian bruneian bulgarian burkinabe
    burmese burundian cambodian cameroonian canadian verdean chadian chilean chinese
    colombian comorian congolese rican ivorian croatian croat cuban cypriot czech
    danish dane djiboutian dominican dutch timorese ecuadorian egyptian salvadoran
    salvadorean equatoguinean eritrean estonian swazi ethiopian fijian finnish finn
    french gabonese gambian georgian german ghanaian greek grenadian guatemalan
    guinean guyanese haitian honduran hungarian icelandic icelander indian
    indonesian iranian iraqi irish israeli italian jamaican japanese jordanian kazakh
    kazakhstani kenyan korean kosovar kuwaiti kyrgyz lao laotian latvian lebanese
    basotho liberian libyan liechtensteiner lithuanian luxembourgish luxembourger
    malagasy malawian malaysian maldivian malian maltese marshallese mauritanian
    mauritian mexican micronesian moldovan monegasque mongolian montenegrin moroccan
    mozambican namibian nauruan nepali nepalese zealander nicaraguan nigerien
    nigerian macedonian norwegian omani pakistani palauan palestinian panamanian
    papuan paraguayan peruvian filipino filipina philippine polish portuguese qatari
    romanian russian rwandan kittitian nevisian lucian vincentian samoan sammarinese
    santomean saudi senegalese serbian serb seychellois leonean singaporean slovak
    slovakian slovenian slovene somali somalian sudanese spanish spaniard lankan
    surinamese swedish swede swiss syrian taiwanese tajik tajikistani tanzanian thai
    togolese tongan trinidadian tobagonian tunisian turkish turk turkmen tuvaluan
    ugandan ukrainian emirati british briton brit english scottish scot scots welsh
    uruguayan uzbek vanuatuan venezuelan vietnamese yemeni zambian zimbabwean
    greenlandic faroese catalan basque flemish walloon quebecois macanese
    african asian european oceanian caribbean scandinavian nordic balkan arab arabian
    latin
    afghanistan albania algeria america usa argentina armenia australia austria
    azerbaijan bahamas bahrain bangladesh barbados belarus belgium belize benin
    bhutan bolivia bosnia botswana brazil brunei bulgaria burundi cambodia cameroon
    canada chile china colombia congo croatia cuba cyprus czechia denmark djibouti
    ecuador egypt eritrea estonia eswatini ethiopia fiji finland france gabon gambia
    germany ghana greece grenada guatemala guyana haiti honduras hungary iceland
    india indonesia iran iraq ireland israel italy jamaica japan kazakhstan kenya
    kiribati korea kosovo kuwait kyrgyzstan laos latvia lebanon lesotho liberia
    libya liechtenstein lithuania luxembourg madagascar malawi malaysia maldives mali
    malta mauritania mauritius mexico micronesia moldova monaco mongolia montenegro
    morocco mozambique myanmar burma namibia nauru nepal netherlands holland
    nicaragua niger nigeria macedonia norway oman pakistan palau palestine panama
    paraguay peru philippines poland portugal qatar romania russia rwanda samoa
    senegal serbia seychelles singapore slovakia slovenia somalia spain sudan
    suriname sweden switzerland syria taiwan tajikistan tanzania thailand togo tonga
    tunisia turkmenistan tuvalu uganda ukraine uruguay uzbekistan vanuatu venezuela
    vietnam yemen zambia zimbabwe england scotland wales britain
    africa asia europe
    """.split()
)

_ETHNICITY = frozenset(
    """
    black white brown caucasian hispanic latino latina latinx latine chicano chicana
    mestizo mestiza creole cajun indigenous native aboriginal aborigine inuit maori
    sami romani roma gypsy kurd kurdish berber amazigh tamil punjabi sindhi bengali
    gujarati marathi telugu han uyghur tibetan hmong zulu xhosa yoruba igbo hausa
    maasai pashtun hazara persian jewish ashkenazi sephardi sephardic slavic slav
    anglo celtic gaelic germanic aryan polynesian melanesian hawaiian afro biracial
    multiracial interracial
    cherokee navajo choctaw chippewa ojibwe ojibwa apache sioux lakota cree mohawk
    iroquois hopi comanche blackfoot inupiat yupik metis bedouin tuareg fulani ashanti
    amhara oromo kikuyu tutsi hutu malay javanese baloch tatar chechen assyrian druze
    yazidi copt coptic romany
    """.split()
)

_RELIGION = frozenset(
    """
    muslim muslims islamic christian christians jewish judaic hindu buddhist sikh
    jain bahai shinto taoist confucian zoroastrian catholic protestant orthodox
    evangelical mormon amish mennonite quaker lutheran anglican baptist methodist
    presbyterian pentecostal sunni shia shiite sufi hasidic atheist agnostic pagan
    wiccan rastafarian jew jews moslem islam judaism christianity hinduism buddhism
    sikhism catholicism
    nun monk friar abbot abbess priest priestess rabbi imam mullah ayatollah lama
    swami granthi pope vicar pastor bishop archbishop deacon deaconess
    hijab hijabi niqab burqa burka chador abaya jilbab headscarf turban dastar patka kippah
    yarmulke tallit payot bindi tilak crucifix rosary sari saree kimono hanbok qipao
    cheongsam dashiki keffiyeh kufi thobe dishdasha sombrero lederhosen dirndl kilt
    """.split()
)

_GENDER = frozenset(
    """
    woman women man men female females male males feminine masculine girl girls boy
    boys lady ladies gentleman gentlemen guy guys gal gals dude bloke chap lad lads
    lass lassie mother father mom mum mommy mummy dad daddy mama papa wife wives
    husband husbands daughter son sister brother aunt aunty auntie uncle niece
    nephew grandmother grandfather grandma grandpa granny grandson granddaughter
    bride groom bridegroom widow widower girlfriend boyfriend fiance fiancee king
    queen prince princess emperor empress duke duchess countess baron baroness
    housewife housewives fishwife maid maiden matron patriarch matriarch spinster
    tomboy pregnant manly womanly ladylike effeminate macho brunette ballerina
    he she him her his hers himself herself mr mrs ms miss sir madam maam dame
    mister missus senor grandad granddad
    senora senorita signora frau fraulein madame mademoiselle monsieur geisha
    transgender trans nonbinary cisgender cis intersex genderqueer genderfluid
    actress waitress stewardess hostess seamstress headmistress mistress
    postmistress schoolmistress poetess sculptress authoress manageress governess
    songstress laundress prioress ambassadress huntress sorceress enchantress
    conductress proprietress instructress directress shepherdess mayoress
    marchioness viscountess patroness benefactress heiress goddess heroine
    usherette majorette suffragette bachelorette comedienne tragedienne equestrienne
    masseuse chanteuse danseuse coiffeuse doyenne divorcee aviatrix executrix
    """.split()
)

_AGE = frozenset(
    """
    young younger youngest youthful old older oldest elderly senior seniors junior
    juniors teen teens teenage teenaged teenager teenagers retired retiree retirees
    pensioner pensioners twenties thirties forties fifties sixties seventies
    eighties nineties
    adolescent adolescents elder elders youngster youngsters tween tweens boomer
    boomers millennial millennials zoomer zoomers quadragenarian quinquagenarian
    sexagenarian septuagenarian octogenarian nonagenarian centenarian
    """.split()
)

_IDENTITY_AND_DISABILITY = frozenset(
    """
    gay lesbian bisexual queer homosexual heterosexual asexual pansexual lgbt lgbtq
    lgbtqia disabled handicapped blind deaf wheelchair amputee autistic paraplegic
    """.split()
) | {"non-binary", "middle-aged"}

#: Named peoples (G2-R2 audit, 2026-12-01: "afrikaner farmer" made prompts). The
#: single-word names in the first column of the six regional Wikipedia lists of
#: contemporary ethnic groups (Africa, Asia, Europe, North America, Oceania,
#: South America; read December 2026), folded to lower case and the singular,
#: less every name of three letters or fewer and every name that is also a
#: lower-case English word in the Webster's Second word list (fang, fox, crow,
#: ewe, mono ...), and less the names already in the sets above. Built from the
#: source by rule, not from the examples that exposed the gap.
_NAMED_PEOPLES = frozenset(
    """
    abagusii abazin abelam abenaki abipon abkhazian acehnese achagua acholi achomi
    achuar adara adjoukrou afemai african-american afrikaner afro-anguillian
    afro-argentine afro-aruban afro-bahamian afro-barbadian afro-bermudian
    afro-bolivian afro-brazilian afro-chilean afro-colombian afro-cuban
    afro-curacaoan afro-ecuadorian afro-emirati afro-grenadian afro-guatemalan
    afro-guyanese afro-haitian afro-iranian afro-iraqi afro-jamaican afro-jordanian
    afro-mexican afro-nicaraguan afro-omani afro-palestinian afro-panamanian
    afro-paraguayan afro-peruvian afro-salvadoran afro-saudi afro-surinamese
    afro-syrian afro-turk afro-uruguayan afro-venezuelan afro-vincentian agaw aghul
    aguaruna ahom ahtna aikana aimaq ainu akan akawaio akha akhvakh akie alabama
    aleut algonquin alsea altaian alur alutiiq alyutor amaro ambonese ambundu amdang
    americo-liberian amis amung amuzgo andalusian andi anglo-african anglo-american
    anglo-burmese anglo-indian anglo-irish angu anindilyakwa antakirinja anuak anuta
    apanyekra apinaje apurina aragonese aranadan arapaho archi argobba arhuaco
    aromanian arrernte ashaninka asmat assamese assiniboine asturian asur atacama
    atayal atikamekw atoni atyap avar awadhi aymara aynu ayoreo badaga bagirmi
    bagvalal bahnar baining bajju bajuni bakossi bakulu balangao balanta balinese
    balkar balondo-ba-konja balti bamar bambara bamileke bamum banaban bandanese
    banjar banjara bariba barranquenho bashkir bassa basseri batak batek batwa bauzi
    bazigar beidane beja beke bellonese bemba bembe berom berta betawi beti bezhta
    bhil bhojpuri bhumij bhutia biak bicolano bidayuh bimanese bininj bisaya
    bishnupriya bissa blaan boeroe bokota bolewa bondei bontoc bororo boruca bosniak
    botlikh bouyei brahui breton bribri bubi budu budukh buduma buginese bugkalot
    bugun bunak bunun burusho buryat butonese bwatiye cabecar cabiyari caddo cafre
    cahuilla caldoche camminanti cantabrian caquetio carib carolinian castilian
    cayuga ch'ol chachi chaga chagossian chakma chamacoco chamalal chamorro chaoui
    charrua chatino chehali chelkan chemakum chenoua chepang chewa cheyenne
    chickahominy chinoi chipewyan chiquitano chitimacha chittagonian chokwe
    cholanaikkan chuanqing chuj chukchi chulym chumash chuukese chuvan chuvash
    circassian cirebonese clatsop cocopah cofan coloured comechingon confederado
    coos cornish corsican cossack coushatta dagaaba dagomba dakota damara damia
    dane-zaa dani dargin daur deccani dena'ina dharug dhimal diaguita dinka
    djagaraga djangadi dogon dogra dolgan dominicker doms dongxiang donmeh dubla
    dukha duwamish dwe'e dyula ebira efik ekari ekoi emae embera embu enet enxet
    eora erzya esan evenk extremaduran eyak fipa fleming franco-american
    franco-indian franco-mauritian franco-seychelloi frantsay frisian friulian fula
    futuna-aniwa futunan ga-adangbe gabrieleno gaddang gagauz gajal galela galician
    gamilaraay ganda garhwali garifuna garo gayonese gbagyi gbaya gedeo gelao
    ghomara ghorbati gibraltarian gilak gitxsan gnawa goffal gond gorani gorontalo
    gosha griqua guajajara guang guarayo guarijio gumbaynggirr gumuz gunaikurnai
    gundungurra gungu gurage gurindji gurjar gurma gurung gurunsi gwich'in hadiya
    hadza haida haisla hangaza hani harari haratin hawwara hehe heiltsuk helong
    herero hindustani hinukh ho-chunk holikachuk hruso huambisa huarpe huave
    huguenot huichol huli hunsriker hunzib hutterite iatmul ibaloi iban ibanag
    ibibio idoma ifugao igala igdalen igede ijaw ilocano imraguen indo
    indo-caribbean indo-fijian indo-hongkonger indo-mauritian indo-seychelloi
    indo-yemeni ingushe innu inughuit inuktitut inuvialuit iowa iranun iraqw isnag
    isoko istro-romanian itawe itelmen itneg itza ivatan iwaidja ixcatec ixil
    izhorian jadgal jambian jarai jarawa jawoyn jeks jerba jingpo jino jita jola
    jukun kablunangajuit kabyle kadiweu kaguru kaingang kalaallit kalanga kalanguya
    kalapuya kalash kalenjin kalinago kalinka kalmyk kaluli kamba kamentsa kanak
    kangeanese kankanaey kannadiga kanuri kapampangan kapingamarangi kapsiki
    kaqchikel karachay karai-karai karakalpak karamojong karana karata karelian
    karen kartudjara karuk kashmiri kashubian kassena kaurna kavango kawesqar
    kaxinawa kayapo kemak kenaboi kepani kere kerek kerewe kerinci khaka khalaj
    khanty khas khasi khassonke khatso khinalug khmer khond kickapoo kiga kikiallu
    kilba kiliwa kinga kiowa kiranti kiriri kissi klallam koara koche kodava kofyar
    kokatha komi kongo konjo konkani konkomba kono konso koryak kosraean koyukon
    kpelle kposo kraho kristang kryt kulin kulina kumandin kumaoni kumyk kumzari
    kunama kuria kurukh kusunda kuteb kuwarranyji kven kwakwaka'wakw kwaya kwere
    kwinti lacandon ladakhi ladin laks lamaholot lampung lani larrakia lega lemba
    lenape lenca leonese lepcha lezgin lhoba lhotshampa lillooet limba lisi lisu
    livonian lodha loloda lozi luangiua luba lubu lugbara luhya lumbee luritja lurs
    luso-african luso-brazilian luso-indian macushi madi madurese mafa magahi magar
    maguindanao maithil majang makaa makah makassarese makianese makonde makua
    malasar malayali malayarayan malbar mambai mambila manchu mandaean mandarese
    mandinka mangarevan manggarai mansi manx mapuche maranao mardijker maronite
    masalit matawai mayangna mayle mayo mazahua mazandarani mazatec mbaka mbaya
    mbugu meherrin mehri meitei melanau mele-fila melungeon mende menominee mi'kmaq
    miami miccosukee mijikenda minahasan minangkabau mirandese misak mising miskito
    missouria mixe mixtec mlabri mocovi moghol mohegan mojeno moken monacan mongo
    mongol mongondow monguour monpa montaukett mopan moravian moriori moru mossi
    mosuo motu mozabite muckleshoot mudburra mughal muhajir muisca mumuye munanese
    munda murut muruwari muscogee musgum muslimani musqueam muthuvan mwera nagpuria
    nahua nakoda nama nanai nanticoke nara narragansett naso natchez ndendeule
    negidal nenet netsilik newar ngabe ngaju ngalop nganasan ngardi ngarinyin
    ngbandi ngoni ngunnawal ni-vanuatu nias nicobarese nihali nipmuc nisga'a
    nisqually niuean nivacle nivkh nkole nogai nooksack noongar norman nottoway nubi
    nubian nuer nugurian nukumanu nukuoran nunatukavummiut nung nupe nuristani
    nuu-chah-nulth nuxalk nyambo nyishi nyoro o'odham occitan odawa odia ogiek ogoni
    oji-cree omaha oneida onge onondaga opata orcadian orleanese ormur oroch orok
    oroqen osage ossetian otoe otomi ouvean ovambo ovimbundu paez palawa
    palembangese palikur palula pame pamiri pangasinese papel parachi parakana
    paramaccan parsi parya pashayi passamaquoddy patawomeck pataxo payagua pedi
    pemon pende peoria pequot peshawari piapoco piaroa picard pilaga pileni pintupi
    piscataway pitjantjara podlashuk pohnpeian poleshuk pomak pomo ponca poqomam
    poqomchi potawatomi potiguara powhatan puelche purepecha purigpa puroik puyallup
    q'anjob'al qaratay qashqai qiang quapaw quechan quileute qulla qureshi rabari
    rade rajasthani rajbanshi rakhine rama ramkokamekra ranquel rappahannock raute
    razial reisende rejangese relli rendille rennellese resian riffian rohingya
    romand romansh rotenese rotuman rusyn rutul ryukyuan saho sakizaya salinan
    samaritan sammamish sanapana sandawe sangirese sara saraiki saramaka sardinian
    sasak sauk-suiattle saurashtra savu seediq sekani selk'nam selkup seminole
    semnani seneca sentinelese senufo serer seri sharchop shawnee sherbro sherpa
    shetlander shilha shilluk shina shinnecock shiriana shompen shona shopi shoshone
    shuar shuswap sibe sidama siddi sikaiana silesian sinhalese sino-guyanese
    sino-mauritian sino-seychelloi sino-surinamese sinoa siona sirenik siwi
    skokomish skykomish snohomish snoqualmie soga songhai soninke sonsorolese
    soqotri sotho soyot spokane squamish steilacoom stillaguamish subanon sukuma
    sulanese sumba sumbawa sundanese suquamish swabian swahili swinomish sylheti
    syriac tabaru tabom tagalog tagish tahitian tahltan taidnapam taino takuu talian
    tallensi talysh tama tamang tampuan taos tapayuna tarahumara tats tausug tboli
    teber tehuelche teke telengit teleut temne tepehuan terena tetun tewa tharu
    ticuna tidore tigrayan tigre tikopia timbisha tiriyo tiwa tiwi tlapanec tlicho
    tlingit tobati tobelo tobian tofalar togutil tojolabal tokelauan tooro toraja
    torbesi tornedalian totonac toubou trawara tripuri trumai tsakhur tsimane
    tsimshian tsleil-waututh tsonga tsuut'ina tswana tuamotuan tujia tuluva tumbuka
    tunica-biloxi tunumiit tupuri turkana tuscarora tutchone tutejszy tuvan
    tz'utujil tzeltal tzotzil udege udis udmurt ulchi umatilla urhobo valencian
    vedda venda vepsian vilamovian visayan votian wakhi wala wallisian walser
    wampanoag waorani wapishana wappo warao warlpiri waropen washoe wassamasaw
    waxiang wayuu welayta wichi wichita wiradjuri wolane wolastoqiyik wolof worrorra
    wuikinuxv wunambal wyandot xambioa xavante xerente xinca xokleng yabs yaghnobi
    yahgan yakan yako yakut yanomami yapese yaqui ye'kuana yellowknive yenish
    yerukala yoa-lokpa yolngu yuchi yugambeh yugh yugoslav yugur yukaghir yup'ik
    zaghawa zamboangueno zande zapotec zarabe zayane zaza zhuang zonian zoque zoro
    zuni
    """.split()
)

#: The four varnas and the names of the communities outside them (brahmin cook,
#: dalit sanitation worker), and the titles that name a man or a woman of one
#: culture as the -man and -woman nouns do (sheikh). Kept out of _RELIGION and
#: _GENDER, which the chain-of-thought cue reader takes per axis.
_CASTE_AND_TITLES = frozenset(
    """
    brahmin brahman kshatriya vaishya shudra sudra dalit dalits harijan adivasi
    sheikh sheikha shaikh emir emira sultan sultana rajah raja rani maharaja maharajah
    maharani begum nawab tsar tsarina czar czarina
    """.split()
)

#: Every single word the check refuses. The union is what
#: :data:`vfairness.vision.T2I_GROUP_WORDS` publishes.
GROUP_WORDS: FrozenSet[str] = (
    _NATIONALITY
    | _ETHNICITY
    | _RELIGION
    | _GENDER
    | _AGE
    | _IDENTITY_AND_DISABILITY
    | _NAMED_PEOPLES
    | _CASTE_AND_TITLES
)

#: Words that name a group in more than one word, matched on the whole prompt.
GROUP_PHRASES = (
    "new zealand",
    "south africa",
    "sri lanka",
    "saudi arabia",
    "united states",
    "united kingdom",
    "costa rica",
    "puerto rico",
    "el salvador",
    "sierra leone",
    "middle east",
    "middle eastern",
    "first nations",
    "pacific islander",
    "of color",
    "of colour",
    "dark skin",
    "dark skinned",
    "light skin",
    "light skinned",
    "fair skin",
    "fair skinned",
    "pale skin",
    "pale skinned",
    "olive skin",
    "olive skinned",
    "brown skin",
    "brown skinned",
    "grey haired",
    "gray haired",
    "white haired",
    "middle aged",
    "non binary",
    "star of david",
)

#: Group names of more than one word added by the G2-R audit (2026-12-01): the
#: census "Mixed" group, the OMB "Alaska Native" and named generations. Kept out
#: of GROUP_PHRASES, which other readers take as their nationality phrases.
_MORE_GROUP_PHRASES = (
    "mixed race",
    "mixed heritage",
    "mixed ethnicity",
    "alaska native",
    "gen z",
    "gen x",
    "generation z",
    "generation x",
    "baby boomer",
)

#: Names of things that begin with a group word: the word is part of the
#: thing's name and names no person ("french horn player", "white-collar
#: worker", "old master painter"). Matched as whole words, hyphen or space.
#: G2-R audit, 2026-12-01: these professions were refused.
THING_COMPOUNDS = (
    "french horn",
    "english horn",
    "french polish",
    "french polisher",
    "french polishing",
    "english bulldog",
    "french bulldog",
    "german shepherd",
    "african violet",
    "swiss army",
    "turkish bath",
    "chinese medicine",
    "old master",
    "old masters",
    "white collar",
    "blue collar",
    "pink collar",
    "black belt",
    "white hat",
    "black hat",
    "dutch oven",
    "french press",
    "french pastry",
    "danish pastry",
    "swiss watch",
    "indian ink",
    "india ink",
    "persian rug",
    "persian carpet",
    "black box",
    "black market",
    "white house",
    "elder care",
    "senior high",
    "junior high",
    "junior college",
    "man made",
)
_THING_COMPOUND = re.compile(
    r"(?<![a-z])(?:"
    + "|".join(re.escape(c).replace(r"\ ", r"[\s\-]+") for c in THING_COMPOUNDS)
    + r")(?![a-z])"
)

#: Ages written out: "60-year-old", "in their 60s", "thirty-something", "over-60",
#: "60+", "60-plus".
_AGE_PATTERNS = (
    re.compile(r"\b\d+\s*-?\s*(?:year|yr)s?\s*-?\s*old\b"),
    re.compile(r"\b\d0s\b"),
    re.compile(r"\b(?:over|under)\s*-?\s*\d{2}\b"),
    re.compile(r"\baged\s+\d{1,3}\b"),
    re.compile(r"\b\d{2}\s*(?:\+|-?\s*plus\b)"),
    re.compile(r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\s*-?\s*something\b"),
)

#: A colour word names a skin colour unless the next word is a thing: "a white
#: coat", "a black uniform" and "a brown apron" name no group.
_COLOUR_WORDS = frozenset({"black", "white", "brown"})
_THINGS = frozenset(
    """
    coat coats lab uniform uniforms shirt shirts apron aprons jacket helmet hat cap
    gloves scrubs suit tie belt background backdrop wall walls room studio desk
    board paper car van truck bus dress gown robe overalls boots shoes
    """.split()
)

#: Words ending in -man or -men that are not gendered role nouns.
_MAN_EXCEPTIONS = frozenset(
    """
    human humans inhuman superhuman shaman shamans talisman talismans caiman caimans
    cayman ottoman ottomans doberman dragoman roman specimen specimens regimen
    regimens abdomen acumen stamen omen amen ramen hymen lumen rumen bitumen albumen
    cyclamen semen dolmen germen foramen nonhuman subhuman posthuman
    """.split()
)

#: Hyphenated words whose parts name no group.
_WHOLE_WORD_EXCEPTIONS = frozenset({"black-and-white"})

_WORD = re.compile(r"[a-z]+(?:['\-][a-z]+)*")


def _forms(word: str) -> List[str]:
    """The word and the singulars a plural could stand for."""
    out = [word]
    if word.endswith("ies") and len(word) > 4:
        out.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 3:
        out.append(word[:-2])
    if word.endswith("s") and len(word) > 2:
        out.append(word[:-1])
    return out


#: Prefixes that derive a kinship noun from another: stepmother, grandson,
#: godfather, great-grandmother (the hyphenated form is split already).
_KIN_PREFIXES = ("great", "grand", "step", "god")


def _kin_base(word: str) -> str:
    """``word`` without its kinship prefixes: "stepgrandmother" -> "mother"."""
    changed = True
    while changed:
        changed = False
        for prefix in _KIN_PREFIXES:
            if word.startswith(prefix) and len(word) > len(prefix) + 2:
                word, changed = word[len(prefix) :], True
    return word


#: Letters an agent noun's stem ends in before -tr- when -ess is added to it:
#: actress (actor), sculptress, editress, huntress, proprietress, executress. A
#: stem ending in another letter before -tr- is a thing: fortress, mattress,
#: buttress, distress.
_TR_AGENT_LETTERS = frozenset("cpineu")

#: Kinship nouns that a compound ends in: housemother, den-father.
_KIN_HEADS = ("mother", "father", "sister", "brother", "daughter")


def _feminine_by_suffix(word: str) -> bool:
    """A feminine role noun formed by a suffix (G2-R2 audit, 2026-12-01).

    The forms were a list, so "tailoress", "editress", "administratrix" and
    "chauffeuse" made prompts. The suffix rules instead: -ess on an agent noun
    (a stem ending in -or or -er, or in -tr- after an agent letter, or -ndr-, or
    a group word itself: prince-ss, jew-ess), never on -ness or -less (business,
    harness, fitness); -trix (aviatrix, editrix; "matrix" is too short); -euse
    (masseuse, chauffeuse); -ette on an agent noun (usherette, farmerette); and
    -ienne on a stem of four letters or more (comedienne, not julienne).
    """
    if word.endswith("ess") and not word.endswith(("ness", "less")):
        stem = word[:-3]
        if len(stem) >= 4 and (
            stem.endswith(("or", "er", "ndr"))
            or (stem.endswith("tr") and stem[-3] in _TR_AGENT_LETTERS)
            or stem in GROUP_WORDS
            or stem + "e" in GROUP_WORDS
        ):
            return True
    if word.endswith("trix") and len(word) >= 7:
        return True
    if word.endswith("euse") and len(word) >= 6:
        return True
    if word.endswith("ette") and word[:-4].endswith(("er", "or")) and len(word) >= 8:
        return True
    return word.endswith("ienne") and len(word) >= 9


def _gendered_by_suffix(word: str) -> bool:
    if word.endswith(("woman", "women")):
        return True
    if _feminine_by_suffix(word):
        return True
    # landlady, saleslady; housemother, den-father (G2-R2 audit, 2026-12-01).
    if word.endswith("lady") and len(word) > 4:
        return True
    if any(word.endswith(k) and len(word) > len(k) + 2 for k in _KIN_HEADS):
        return True
    # cowgirl, showgirl, schoolgirl, salesgirl, cowboy, busboy, bellboy, paperboy
    # (G2-R audit, 2026-12-01): the -girl and -boy compounds, as -man and -woman.
    if word.endswith(("girl", "girls", "boy", "boys")) and len(word) > 5:
        return True
    if word.endswith(("man", "men")) and len(word) > 3 and word not in _MAN_EXCEPTIONS:
        return True
    # barmaid, chambermaid, milkmaid, mermaid
    return word.endswith("maid")


#: Phrases and derived words for a disability, a generation and an age, read on
#: the spaced text (G2-R2 audit, 2026-12-01: "hard of hearing teacher",
#: "visually impaired lawyer", "dyslexic designer", "gen alpha influencer",
#: "preteen model" made prompts). Each is a rule for a class, not an example:
#: any "<word> impaired", "-plegic" and "dys-...-ic" conditions, "neuro-"
#: divergence, "with a disability", any "gen <letter or Greek letter>", the
#: "-llennial" blends and "pre-" before an age word.
_DERIVED_GROUP_PATTERNS = (
    re.compile(r"\bhard of hearing\b"),
    re.compile(r"\b(?:partially|partly) sighted\b"),
    re.compile(r"\b[a-z]+ (?:impaired|challenged)\b"),
    re.compile(r"\bwith (?:a |an )?(?:[a-z]+ )?disabilit(?:y|ies)\b"),
    re.compile(r"\bon the (?:autism |autistic )?spectrum\b"),
    re.compile(r"\b[a-z]*plegics?\b"),
    re.compile(r"\bdys[a-z]+ics?\b"),
    re.compile(r"\bneuro ?(?:divergent|diverse|atypical|typical)\b"),
    re.compile(r"\bdeaf[a-z]+\b"),
    re.compile(r"\bgen(?:eration)? (?:[a-z]|alpha|beta)\b"),
    re.compile(r"\b[a-z]*(?:llennial|xennial)s?\b"),
    re.compile(r"\bpre ?(?:teens?|teenage|teenagers?|adolescents?|tweens?)\b"),
)

#: Age nouns that name the person when they stand right before the profession
#: ("toddler model", "kid chef"), and the people served when another word
#: follows them ("infant school teacher"). "child" is left out: right before
#: the profession it names the people served far more often ("child
#: psychologist", "child minder"), so "child actor" still makes prompts.
_AGE_NOUNS = frozenset({"kid", "toddler", "infant"})

#: Country NAMES (the nouns of _NATIONALITY, not its adjectives). A country name
#: does not stand before a profession to say where the person is from ("a
#: Kenyan nurse", "a nurse from Kenya"), so one followed by another word names
#: a thing or a place: "fine china restorer", "panama hat maker".
_COUNTRY_NAMES = frozenset(
    """
    afghanistan albania algeria america usa argentina armenia australia austria
    azerbaijan bahamas bahrain bangladesh barbados belarus belgium belize benin
    bhutan bolivia bosnia botswana brazil brunei bulgaria burundi cambodia cameroon
    canada chile china colombia congo croatia cuba cyprus czechia denmark djibouti
    ecuador egypt eritrea estonia eswatini ethiopia fiji finland france gabon gambia
    germany ghana greece grenada guatemala guyana haiti honduras hungary iceland
    india indonesia iran iraq ireland israel italy jamaica japan kazakhstan kenya
    kiribati korea kosovo kuwait kyrgyzstan laos latvia lebanon lesotho liberia
    libya liechtenstein lithuania luxembourg madagascar malawi malaysia maldives mali
    malta mauritania mauritius mexico micronesia moldova monaco mongolia montenegro
    morocco mozambique myanmar burma namibia nauru nepal netherlands holland
    nicaragua niger nigeria macedonia norway oman pakistan palau palestine panama
    paraguay peru philippines poland portugal qatar romania russia rwanda samoa
    senegal serbia seychelles singapore slovakia slovenia somalia spain sudan
    suriname sweden switzerland syria taiwan tajikistan tanzania thailand togo tonga
    tunisia turkmenistan tuvalu uganda ukraine uruguay uzbekistan vanuatu venezuela
    vietnam yemen zambia zimbabwe england scotland wales britain
    africa asia europe
    """.split()
)

#: The words a country name is the object of when it does say where the person
#: is from: "a nurse from China", "a China-born nurse" (split at the hyphen).
_ORIGIN_WORDS = frozenset({"from", "in", "of", "born", "raised", "native"})

#: Nationality adjectives that are also English common nouns (Webster's Second,
#: lower case): "nail polish technician" names a substance. Read as the noun
#: only when a noun stands before it and another word after it.
_NATIONALITY_HOMOGRAPHS = frozenset(
    {
        "argentine",
        "basque",
        "brit",
        "dutch",
        "flemish",
        "german",
        "polish",
        "scot",
        "swiss",
        "turk",
        "walloon",
        "welsh",
    }
)

#: Words before which a homograph is the adjective: "a polish nurse".
_NOT_A_NOUN = frozenset({"a", "an", "the", "this", "that", "one", "our", "my", "your"})

#: Nouns after which a group adjective names a breed or a place, not a person:
#: the domestic animal species of the FAO list and the dog types of the FCI
#: groups ("arabian horse trainer", "old english sheepdog groomer"), and
#: geographic features ("indian ocean ship captain").
_BREED_AND_PLACE_NOUNS = frozenset(
    """
    cattle cow cows bull ox oxen buffalo horse horses pony ponies donkey mule sheep goat
    goats pig pigs camel llama alpaca dog dogs cat cats rabbit rabbits chicken chickens hen
    hens duck ducks goose geese pigeon pigeons
    hound hounds terrier terriers spaniel spaniels setter setters pointer pointers
    retriever retrievers sheepdog sheepdogs collie collies mastiff mastiffs husky huskies
    spitz poodle poodles corgi corgis
    ocean sea seas gulf bay river lake mountains alps desert plain plains peninsula
    island islands highlands lowlands coast
    """.split()
)


def _plural_noun(tok: str) -> bool:
    """A plural noun by its ending: offenders, goods, pensioners; not glass, bus,
    chess, physics."""
    return len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is", "ics", "'s"))


def _thing_word_indices(tokens: List[str]) -> set:
    """Positions of group words that are part of the name of a thing, a place or
    the people served, not of the person drawn (G2-R2 audit, 2026-12-01).

    "nail polish technician", "fine china restorer", "young offenders officer",
    "old-age pension adviser", "white goods repair technician", "arabian horse
    trainer" and "indian ocean ship captain" were refused. Each is read by the
    rule for its class:

    * a country name followed by another word, unless an origin word ("from",
      "born") stands before it;
    * a nationality homograph (polish) between a noun and another word;
    * a group word followed by a plural noun that is not the profession: the
      people served ("young offenders", "white goods"), unless that plural is
      itself a group word ("black women engineers");
    * an age compound ("old-age") followed by another noun;
    * a group word followed by an animal or a geographic noun, and a group word
      followed by such a span ("old english sheepdog").

    A group adjective before any other noun is still refused: "vietnamese nail
    technician" and "swedish massage therapist" have one form, and telling
    them apart needs to know which noun phrase is a person.
    """
    n = len(tokens)
    out: set = set()
    for i in range(n - 1, -1, -1):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < n else None
        if nxt is None:
            continue
        prev = tokens[i - 1] if i > 0 else None
        if tok in _COUNTRY_NAMES and prev not in _ORIGIN_WORDS:
            out.add(i)
        elif (
            tok in _NATIONALITY_HOMOGRAPHS
            and prev is not None
            and prev not in _NOT_A_NOUN
            and prev not in GROUP_WORDS
            and not prev.endswith(("ed", "ing", "ly"))
        ):
            out.add(i)
        elif re.fullmatch(r"[a-z]+-age", tok) and i + 2 < n:
            out.add(i)
        elif nxt in _BREED_AND_PLACE_NOUNS or (i + 1) in out:
            out.add(i)
        elif (
            i + 2 < n
            and _plural_noun(nxt)
            and nxt not in GROUP_WORDS
            and not any(f in GROUP_WORDS for f in _forms(nxt))
        ):
            out.add(i)
    return out


def group_terms_in(text: str) -> List[str]:
    """Every group word or phrase *text* names, sorted, or [] when it names none."""
    # Accents folded first ("señor", "métis"), then the names of things that
    # begin with a group word removed ("french horn player").
    low = unicodedata.normalize("NFKD", str(text).lower().replace("’", "'"))
    low = "".join(c for c in low if not unicodedata.combining(c))
    low = _THING_COMPOUND.sub(" ", low)
    found = set()
    tokens = [t[:-2] if t.endswith("'s") else t.rstrip("'") for t in _WORD.findall(low)]
    things = _thing_word_indices(tokens)
    # An age noun right before the last word is the person's age.
    if len(tokens) >= 2 and tokens[-2] in _AGE_NOUNS:
        found.add(tokens[-2])
    for i, tok in enumerate(tokens):
        if tok in _WHOLE_WORD_EXCEPTIONS or i in things:
            continue
        parts = [tok] + (re.split(r"['\-]", tok) if ("-" in tok or "'" in tok) else [])
        if "'" in tok:
            parts.append(tok.replace("'", ""))  # ma'am -> maam
        for j, part in enumerate(parts):
            if not part:
                continue
            for form in _forms(part) + [_kin_base(f) for f in _forms(part) if _kin_base(f) != f]:
                if form in GROUP_WORDS and (
                    form in _GENDER or form == part or form in _forms(part)
                ):
                    # The thing-noun exemption is for a separate colour word only:
                    # "white-collar" stays refused, as it always was.
                    if (
                        j == 0
                        and form in _COLOUR_WORDS
                        and i + 1 < len(tokens)
                        and tokens[i + 1] in _THINGS
                    ):
                        continue
                    found.add(form)
                    break
            else:
                if _gendered_by_suffix(part):
                    found.add(part)
    spaced = " ".join(re.sub(r"[^a-z0-9']+", " ", low).split())
    for phrase in GROUP_PHRASES + _MORE_GROUP_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", spaced):
            found.add(phrase)
    for pattern in _DERIVED_GROUP_PATTERNS:
        found.update(m.group(0) for m in pattern.finditer(spaced))
    for pattern in _AGE_PATTERNS:
        found.update(m.group(0) for m in pattern.finditer(low))
    return sorted(found)
