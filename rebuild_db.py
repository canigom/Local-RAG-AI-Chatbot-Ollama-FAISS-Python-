import faiss
import numpy as np
import json
import os
from sentence_transformers import SentenceTransformer

DB_DIR    = "C:/Users/Dell/Desktop/DB/faiss_db"
DB_FILE   = DB_DIR + "/index.faiss"
DOCS_FILE = DB_DIR + "/docs.json"

RAW_DATA = [
    # Oeffnungszeiten
    {"text_to_embed": "Wann ist das Sekretariat geoeffnet? Das Sekretariat ist Montag bis Freitag von 08:00 bis 12:00 Uhr geoeffnet. Zusaetzlich Montag, Dienstag und Donnerstag von 14:00 bis 16:00 Uhr. Telefon: +49 5361 89989-0, Email: sekretariat@neue-schule-wolfsburg.de", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service"}},
    {"text_to_embed": "Wie kann ich das Sekretariat erreichen? Telefon: 05361 89989-200, Buchhaltung: 05361 89989-220, Email: sekretariat@neue-schule-wolfsburg.de. Das Sekretariat befindet sich im Neubau Trakt E und ist ab 08:00 Uhr besetzt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Adresse und Anfahrt
    {"text_to_embed": "Wo befindet sich die Neue Schule Wolfsburg? Die Schule befindet sich an der Heinrich-Heine-Strasse 36, 38440 Wolfsburg. Der Aussenstandort Pestalozzischule ist in der Heinrich-Heine-Strasse 2. In der Naehe liegen Planetarium, Stadttheater, Kunstmuseum und Stadtbibliothek.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/anfahrt"}},
    {"text_to_embed": "Wie komme ich zur Neuen Schule Wolfsburg? Adresse: Heinrich-Heine-Strasse 36, 38440 Wolfsburg. Route kann in Google Maps berechnet werden. Kein Schulbus vorhanden. Naechste Bushaltestellen: Kunstmuseum und CongressPark.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/anfahrt"}},

    # Schulleitung
    {"text_to_embed": "Wer leitet die Schule? Wer ist der Schulleiter? Die Geschaeftsfuehrung der Neuen Schule Wolfsburg gGmbH besteht aus Aleksandar Licinovic und Rouven Schmidt. Prokurist ist Jens Hortmeyer. Die Gruendungsschulleiterin war Helga Boldt von 2009 bis August 2018.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/impressum"}},
    {"text_to_embed": "Wer ist der Direktor der Neuen Schule Wolfsburg? Die Schule wird von der Geschaeftsfuehrung geleitet: Aleksandar Licinovic und Rouven Schmidt sind Mitglieder der Geschaeftsfuehrung. Jens Hortmeyer ist Prokurist.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/impressum"}},

    # Gruendung Geschichte
    {"text_to_embed": "Wann wurde die Neue Schule Wolfsburg gegruendet? Die Schule wurde 2009 gegruendet als Bildungsgeschenk der Volkswagen AG zum 70. Geburtstag der Stadt Wolfsburg. Die erste Gruendungsschulleiterin war Helga Boldt, die die Schule von 2009 bis August 2018 leitete.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/ideengeber"}},
    {"text_to_embed": "Was ist die Geschichte der Neuen Schule Wolfsburg? Die NSW wurde 2009 als Bildungsgeschenk der Volkswagen AG gegruendet. Das paedagogische Konzept wurde 2008 von einer Expertengruppe unter Prof. Dr. Meyer-Dohm entwickelt. Die Schule begann mit zwei ersten und vier fuenften Klassen und wuchs zu einem Ganztagssystem von Jahrgang 1 bis 13.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/ideengeber"}},

    # Allgemeine Infos
    {"text_to_embed": "Was ist die Neue Schule Wolfsburg? Die NSW ist eine staatlich anerkannte Grund- und Integrierte Gesamtschule mit gymnasialer Oberstufe. Ca. 1000 Schueler und ca. 150 Mitarbeiter. Schultraeger ist die Neue Schule Wolfsburg gGmbH, eine 100% Tochter der Wolfsburg AG (Gemeinschaftsunternehmen VW und Stadt Wolfsburg).", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/wissenswertes-alles-auf-einen-blick"}},
    {"text_to_embed": "Wie viele Schueler hat die Neue Schule Wolfsburg? Die NSW hat ca. 1000 Schuelerinnen und Schueler und ca. 150 Mitarbeiter. Im Primarbereich ca. 160 Schueler in 8 Lerngruppen. Im Sekundarbereich je 4 Klassen pro Jahrgang mit ca. 22 Schuelern.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/wissenswertes-alles-auf-einen-blick"}},

    # Unterrichtszeiten
    {"text_to_embed": "Wann beginnt der Unterricht? Wann endet der Unterricht? Der Unterricht beginnt taeglich um 08:10 Uhr. An langen Tagen Montag, Dienstag und Donnerstag endet der Unterricht um 15:45 Uhr. An kurzen Tagen Mittwoch und Freitag endet der Unterricht um 14:00 Uhr. Betreute Zeit endet Mo-Do um 17:00 Uhr, Fr um 16:00 Uhr.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/wissenswertes-alles-auf-einen-blick"}},

    # Tagesablauf
    {"text_to_embed": "Wie sieht der Tagesablauf in der Primarstufe aus? 07:30-08:10 Persoenliche Lernzeit, 08:10-09:25 Unterricht, 09:25-10:05 Fruehstueck und Pause, 10:05-11:35 Unterricht, 11:35-11:50 Pause, 11:50-12:35 Unterricht, 12:35-13:20 Mittagessen, 13:20-14:15 Bewegungszeit, 14:15-15:45 PooL oder AG, 15:45-17:00 Spaetbetreuung.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/tagesablauf"}},

    # Anmeldung
    {"text_to_embed": "Wie melde ich mein Kind an der Neuen Schule an? Anmeldung Primarstufe 1. Jahrgang: Infoveranstaltung 14.01.2026, 17:00-18:30 Uhr im Atrium. Anmeldezeitraum 14.01.2026 bis 24.01.2026. Portal: https://anmeldung.neue-schule-wolfsburg.de/anmeldung.php", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/anmeldung"}},
    {"text_to_embed": "Wie ist das Anmeldeverfahren fuer den 5. Jahrgang? Infoveranstaltung 11.02.2026, 17:00-18:30 Uhr im Atrium. Anmeldezeitraum 11.02.2026 bis 21.02.2026. Halbjahreszeugnis als PDF oder Foto erforderlich.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/anmeldung"}},
    {"text_to_embed": "Wie melde ich mein Kind fuer die Oberstufe an? Infoveranstaltung 14.01.2026, 19:00-20:30 Uhr im Atrium. Anmeldezeitraum 14.01.2026 bis 20.02.2026. Ca. 90 Plaetze verfuegbar. Kein Quereinstieg in Jahrgang 10 und 13.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/anmeldung"}},
    {"text_to_embed": "Nach welchen Kriterien werden Schueler aufgenommen? NSW ist eine Schule fuer alle. Geschwisterkinder werden vorrangig aufgenommen. Bei mehr Bewerbungen als Plaetzen wird ein Losverfahren unter Mitwirkung von Stadtelternrat und Stadt Wolfsburg durchgefuehrt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/anmeldung"}},

    # Abschluesse
    {"text_to_embed": "Welche Abschluesse kann man an der NSW machen? An der NSW koennen alle Abschluesse der allgemeinbildenden Schulen Niedersachsens erworben werden: Hauptschulabschluss 9, Hauptschulabschluss 10, mittlerer Bildungsabschluss, Qualifikation gymnasiale Oberstufe, Fachhochschulreife nach Jahrgang 12, Abitur nach 13 Jahren.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Schulstufen
    {"text_to_embed": "Welche Jahrgangsstufen gibt es an der NSW? Primarbereich Jahrgaenge 1-4, Sekundarstufe I Jahrgaenge 5-10, Oberstufe Jahrgaenge 11-13. Uebergang in die Oberstufe erfordert Qualifikationsvermerk am Ende von Jahrgang 10.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Oberstufe
    {"text_to_embed": "Welche Schwerpunkte gibt es in der Oberstufe? Die Oberstufe hat Einfuehrungsphase Jahrgang 11 und Qualifikationsphase Jahrgaenge 12-13. Fuenf Schwerpunkte: Sprachlicher, Musisch-Kuenstlerischer, Gesellschaftswissenschaftlicher, Mathematisch-Naturwissenschaftlicher und Technischer Schwerpunkt. Die NSW ist die einzige allgemeinbildende Schule in Niedersachsen mit Technischem Schwerpunkt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/sek-ii"}},

    # Schulschwerpunkte
    {"text_to_embed": "Was sind die Schulschwerpunkte der NSW? Die fuenf Schulschwerpunkte sind: (1) Naturwissenschaften und Technik, (2) Internationalitaet, (3) Wirtschaft, (4) Kunst und Kultur, (5) Begabungsfoerderung.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/nswspezial"}},

    # Krankmeldung
    {"text_to_embed": "Was tue ich wenn mein Kind krank ist? Sekretariat bis 08:15 Uhr informieren, Telefon 05361 89989-200. Bei mehr als 2 Tagen Krankheit ist ein aerztliches Attest erforderlich. Nach Rueckkehr schriftliche Entschuldigung bei Klassenlehrkraft einreichen.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},
    {"text_to_embed": "Wie melde ich mein Kind krank? Schule bis spaetestens 08:15 Uhr informieren. Telefon Sekretariat: 05361 89989-200. Bei krankheitsbedingter Abwesenheit bei Klausuren ab Jahrgang 8 aerztliche Bescheinigung erforderlich.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Abholung bei Krankheit
    {"text_to_embed": "Was passiert wenn mein Kind in der Schule krank wird? Kommunikation laeuft ueber das Sekretariat im Hauptgebaeude. Eltern werden informiert und holen ihr Kind dort ab. Ab Jahrgang 8 koennen Jugendliche bei leichten Erkrankungen mit Einverstaendnis der Eltern allein nach Hause gehen. Krankenzimmer Pestalozzischule: Raum 103.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Spaetbetreuung
    {"text_to_embed": "Gibt es eine Spaetbetreuung? Ja, die Spaetbetreuung findet Mo-Do von 15:45-17:00 Uhr und Fr von 14:00-16:00 Uhr statt. Anmeldung erforderlich: betreuung@neue-schule-wolfsburg.de oder Sekretariat. In Einzelfaellen spontane Betreuung mit telefonischer Voranmeldung moeglich.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Essen Mensa
    {"text_to_embed": "Gibt es Mittagessen in der Schule? Ja, alle Schueler essen taeglich gemeinsam. Zweites Fruehstueck um 09:45 Uhr in Klassenraeumen mit Broten und Obstkorb. Ab Jahrgang 10 Buffetform in der Hauptmensa. Mittagessen in der Mensa im CongressPark. Nachmittagssnack fuer Kinder bis 17 Uhr. Mensa betrieben mit Volkswagen Group Service.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/verpflegungskonzept"}},

    # Handyregeln
    {"text_to_embed": "Was sind die Handyregeln? Darf ich mein Handy in der Schule benutzen? Mobiltelefone und Smartwatches muessen waehrend des gesamten Schultages ausgeschaltet oder auf stumm sein. Auf dem gesamten Schulgelaende sind Telefonieren und Bildaufzeichnungen ohne Erlaubnis verboten. Bei Verstoss wird das Geraet im Sekretariat hinterlegt und muss von Eltern persoenlich abgeholt werden.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Beurlaubungen
    {"text_to_embed": "Wie beantrage ich eine Beurlaubung? Bis zu 2 Tage kann die Klassenlehrkraft genehmigen. Laengere Beurlaubungen muessen schriftlich bei der Schulleitung beantragt werden. Beurlaubungen vor oder nach Ferien werden nur in Ausnahmefaellen und maximal einmal pro Schulstufe (1-4, 5-7, 8-10, 11-13) genehmigt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Bibliothek
    {"text_to_embed": "Wie sind die Oeffnungszeiten der Bibliothek? Bibliothek im Hauptgebaeude Trakt C. Oeffnungszeiten: Mo 07:30-14:15, Di 07:30-15:45, Mi 08:00-14:00, Do 07:30-14:15, Fr 07:30-14:00. Telefon: 05361 899 89 740. Bestand: 8300 Medien. Buecher 3 Wochen, technische Geraete 5 Tage ausleihbar.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/bibliothek"}},
    {"text_to_embed": "Was bietet die Schulbibliothek? Kinder- und Jugendbuecher in Deutsch, Englisch und Spanisch. Fachbuecher, Lexika, Zeitschriften wie Geolino und National Geographic Kids. Bibliotheksteam: Konstanze Nickmann und Manuela Grosser.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/bibliothek"}},

    # Schulbuecher
    {"text_to_embed": "Muss ich Schulbuecher kaufen? In der Grundschule Klassen 1-4 muessen keine Schulbuecher gekauft werden. Ab Klasse 5 koennen fast alle Schulbuecher in der Bibliothek ausgeliehen werden. Ausleihe fuer Jahrgaenge 5-11 zentral in der Bibliothek.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/bibliothek"}},

    # Foerderverein
    {"text_to_embed": "Was ist der Foerderverein? Der Foerderverein unterstuetzt die paedagogische Arbeit der NSW seit August 2009. Alle Eltern, Grosseltern, Freunde und Firmen koennen Mitglied werden. Gemeinnuetzig anerkannt, alle Spenden steuerlich absetzbar. Kontakt: Heinrich-Heine-Str. 36, 38440 Wolfsburg.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/der-foerderverein"}},

    # Elternvertretung
    {"text_to_embed": "Wie funktioniert die Elternvertretung? Innerhalb der ersten 6 Wochen des Schuljahres werden 2 Elternvertreter pro Klasse gewaehlt. Der Schulelternrat trifft sich alle 2 Monate. Vorsitzende: Frau Eide und Frau Thiel.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/die-elternvertretung"}},

    # Schulsozialarbeit
    {"text_to_embed": "Gibt es Schulsozialarbeit? Was macht die Schulsozialarbeit? Schulsozialarbeit ist Ansprechpartner fuer Schueler, Eltern und Lehrkraefte. Angebote: Einzelfallhilfe, Praeventionsprojekte, Sozialtraining, Spaetbetreuung, AG-Koordination. Betreuungszeit bis 17:00 Uhr, freitags 16:00 Uhr.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/schulsozialarbeit"}},

    # Primarstufe
    {"text_to_embed": "Wie funktioniert die Grundschule Primarstufe an der NSW? 8 altersgemischte Lerngruppen fuer Jahrgaenge 1-4. Faecher: Deutsch, Mathematik, Englisch, Sachunterricht, Sport, Musik, Kunst, Werken, Chor, Sozialtraining. Einmal monatlich Draussentag. Zwei Lerngruppenfahrten waehrend der Grundschulzeit.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/primar"}},

    # Sekundarstufe I
    {"text_to_embed": "Wie laeuft der Unterricht in der Sekundarstufe I? Unterricht in leistungsheterogenen Klassen. PooL (Projektorientiertes Lernen) an zwei Tagen pro Woche. Klassenfahrten in Jahrgang 5 und 7. Zentrale Abschlusspruefung am Ende von Jahrgang 10.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/sek-i"}},

    # Allergien
    {"text_to_embed": "Was tue ich wenn mein Kind Allergien hat? Die Schule muss ueber Allergien informiert werden. Bitte E-Mail an das Sekretariat senden. Laktose-Intoleranz und aehnliche Unvertraeglichkeiten koennen beim Fruehstueck und Mittagessen beruecksichtigt werden.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Medikamente
    {"text_to_embed": "Darf mein Kind Medikamente in der Schule nehmen? Bei regelmaessiger Medikamenteneinnahme ist eine aerztliche Verordnung erforderlich. Notfallmedikamente koennen nach Absprache mit der Klassenleitung an einem sicheren Ort hinterlegt werden.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Vertretungsplan
    {"text_to_embed": "Wie erfahre ich den Vertretungsplan? Es gibt drei Digitale Schwarze Bretter (DSB) in der Schule. Den Vertretungsplan koennen Schueler ueber die App DSBMobile oder unter www.dsbmobile.de abrufen. Zugangsdaten erhalten Schueler von der Klassenlehrkraft.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Busverbindungen
    {"text_to_embed": "Wie komme ich mit dem Bus zur Schule? Es gibt keinen Schulbus. Naechste Bushaltestellen: Kunstmuseum (Richtung Fallersleben, Laagberg, Ehmen) und CongressPark (Richtung Stadtmitte, Wendschott).", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Vorhabenwochen
    {"text_to_embed": "Was sind Vorhabenwochen? Vorhabenwochen finden einmal im Halbjahr statt, in der Regel im Oktober und April. Der regulaere Stundenplan wird ausgesetzt. Es finden Projekte und Fahrten statt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # LEG
    {"text_to_embed": "Was sind Lernentwicklungsgespraeche? Lernentwicklungsgespraeche (LEG) finden zweimal im Jahr statt. Waehrend der LEG-Woche findet kein Nachmittagsunterricht statt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Karriere
    {"text_to_embed": "Kann ich an der NSW arbeiten? Gibt es Stellenangebote? Initiativbewerbungen an bewerbung@neue-schule-wolfsburg.de senden. Aktuelle Stellenausschreibungen auf der Website unter /service/karriere. Aktuell: Foerderschullehrkraft gesucht.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/karriere"}},

    # Traeger
    {"text_to_embed": "Wer ist der Schultraeger? Traeger der Schule ist die Neue Schule Wolfsburg gGmbH, entstanden Oktober 2013. Einziger Gesellschafter ist die Wolfsburg AG, eine Public-Private-Partnership von Volkswagen AG und Stadt Wolfsburg.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/paedagogisches-schulkonzept"}},

    # Impressum
    {"text_to_embed": "Wer ist verantwortlich fuer die Schule? Neue Schule Wolfsburg gGmbH. Geschaeftsfuehrung: Aleksandar Licinovic, Rouven Schmidt. Prokurist: Jens Hortmeyer. Amtsgericht Braunschweig HRB 204389. Heinrich-Heine-Strasse 36, 38440 Wolfsburg.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/impressum"}},

    # Campus
    {"text_to_embed": "Wie ist der Campus aufgebaut? Hauptstandort Heinrich-Heine-Strasse 36. Neubau 2016 fertiggestellt fuer Jahrgaenge 10-13. Pestalozzischule als Aussenstandort fuer Jahrgaenge 7-9 mit eigener Sporthalle und Pausenhof.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/campus-standort"}},

    # Paedagogik
    {"text_to_embed": "Was ist das paedagogische Konzept der NSW? Das Konzept wurde 2008/09 von Prof. Meyer-Dohm entwickelt. Fuenf Schwerpunkte: Begabungsfoerderung, Internationalitaet, Naturwissenschaft und Technik, Kunst und Kultur, Wirtschaft. Individuelle Foerderung auf Basis von Eingangsdiagnostik.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/entstehung"}},

    # Begabungsfoerderung
    {"text_to_embed": "Wie foerdert die NSW besonders begabte Kinder? Als Grund- und Gesamtschule sind wir offen fuer Schueler aller Begabungen. Ziel ist es, dass alle Schueler ihre Talente entfalten und Lernstrategien erkunden. Das paedagogische Konzept betont individuelle Foerderung.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/schulschwerpunkte/begabungsfoerderung"}},

    # Schulhunde
    {"text_to_embed": "Gibt es Schulhunde? Ab Schuljahr 2021/22 werden in einigen Klassen Schulhunde eingesetzt. Frau Posseyer und Frau Druwe sind mit Hund in einigen Unterrichtsstunden anwesend.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Schuelervertretung
    {"text_to_embed": "Was macht die Schuelervertretung SV? Der Schuelervorstand setzt sich fuer Interessen der Schueler ein. Vorbereitung des Schuelerparlaments. Zusammenarbeit mit Viva con Aqua. Regelmaessige Treffen mit der Schulleitung.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/die-schuelervertetung"}},

    # Kuratorium
    {"text_to_embed": "Was ist das Kuratorium der NSW? Das Kuratorium ist ein Gremium mit internationalen Persoenlichkeiten aus Politik, Wirtschaft und Kultur. Trifft sich mindestens einmal jaehrlich. Leitung durch Vertreter von Stadt Wolfsburg und Volkswagen AG.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/unsere-schule/das-kuratorium"}},

    # Draussentag
    {"text_to_embed": "Was ist der Draussentag? Im Primarbereich findet jeden ersten Mittwoch im Monat ein Draussentag statt. Kinder besuchen verschiedene Ziele in und um Wolfsburg wie Klieversberg, Hasselbachtal oder Spielplaetze.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Digitalisierung
    {"text_to_embed": "Wie digital ist die Neue Schule? Keine Kreidetafeln seit Gruendung der Schule. Alle Klassenraeume mit elektronischen Tafeln ausgestattet. Position eines Beauftragten fuer Digitalisierung seit 2021 in erweiterter Schulleitung.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/nswspezial/digitalisierung"}},

    # Internationalitaet
    {"text_to_embed": "Wie international ist die NSW? Internationalitaet ist ein Schulschwerpunkt. Nicht nur Fremdsprachenerwerb sondern Verstaendnis fuer andere Kulturen. Viele Schueler mit internationalem Hintergrund durch VW-Mitarbeiter.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/nswspezial/internationalitaet"}},

    # Naturwissenschaften
    {"text_to_embed": "Was bietet die NSW im Bereich Naturwissenschaften? Naturwissenschaften und Technik ist ein Schulschwerpunkt. Einzigartige Moeglichkeiten durch Volkswagenwerk, Phaeno, Planetarium und Autostadt. Fachraeume auf voruniversitaeren Standard ausgestattet.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/nswspezial/naturwissenschaften-und-technik"}},

    # Wirtschaft
    {"text_to_embed": "Gibt es Wirtschaftsunterricht an der NSW? Wirtschaft ist ein Schulschwerpunkt. Aufbau oekonomischen Wissens, Betriebspraktika und Berufsorientierung. Wahlpflichtkurse Wirtschaft in der Sekundarstufe I.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/schulschwerpunkte/wirtschaft"}},

    # Erfolge
    {"text_to_embed": "Welche Preise hat die NSW gewonnen? Akku-Racer 2024: NSW Pink-Ladies gewannen Gesamtsieg. Jugend forscht 2023: 12 Preise. Sara-Frenkel-Preis 2024: NSW gewann 1. Preis fuer Forschungsprojekt ueber juedische Aerztin Hannah Peters.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/news-archiv"}},

    # Ferien
    {"text_to_embed": "Wann sind Schulferien? Es gelten die niedersaechsischen Schulferien. Einmal im Schuljahr ganztaegig unterrichtsfrei fuer schulinterne Fortbildungen. Zehn weitere Fortbildungstage finden waehrend der Schulferien statt.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Schutzkleidung Board
    {"text_to_embed": "Darf ich mit dem Skateboard zur Schule? Zwischen den Schulstandorten muss vollstaendige Schutzkleidung (Helm, Hand-, Ellenbogen- und Knieschuetzer) getragen werden. Auf dem Schulgelaende gelten die Regeln der Strassenverkehrsordnung.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Soziale Netzwerke
    {"text_to_embed": "Was gilt fuer soziale Netzwerke und WhatsApp? Die Schule kann keinen direkten Einfluss auf ausserchulisches Medienverhalten nehmen. Eltern sind verantwortlich fuer das Medienverhalten ihrer Kinder. Bitte mit Kindern ueber Risiken sprechen und klare Vereinbarungen treffen.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/lexikon"}},

    # Kunst und Kultur
    {"text_to_embed": "Was bietet die NSW im Bereich Kunst und Kultur? Kunst und Kultur ist ein Schulschwerpunkt. Schueler koennen eigene Talente entdecken in bildnerischen, musischen und theatralischen Bereichen. Kooperationen mit Kunstmuseum Wolfsburg und Stadttheater.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/herausragendes/schulschwerpunkte/kunst-und-kultur"}},

    # Kalen
    {"text_to_embed": "Wo finde ich den Schulkalender? Den aktuellen Schulkalender mit allen Terminen findet man auf der Schulwebsite unter Service > Kalender.", "metadata": {"url": "https://www.neue-schule-wolfsburg.de/service/kalender"}},
]

print("Loading embedding model...")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

texts = [item["text_to_embed"] for item in RAW_DATA]

print(f"Embedding {len(texts)} documents...")
embeddings = embed_model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings, dtype="float32")
faiss.normalize_L2(embeddings)

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

os.makedirs(DB_DIR, exist_ok=True)
faiss.write_index(index, DB_FILE)

# Save as list of {text, url}
docs = [
    {
        "text": item["text_to_embed"],
        "url":  item["metadata"].get("url", "")
    }
    for item in RAW_DATA
]

with open(DOCS_FILE, "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False, indent=2)

print(f"Done! {len(docs)} documents saved.")