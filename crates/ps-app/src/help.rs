//! One sentence per card of the panel, shown by the «?» beside its title: what the card does and
//! when to reach for it, for someone who has never processed a planetary image.

use ps_core::pipeline::Stage;
use ps_core::tr;

/// What the card of `stage` does and when it helps.
pub fn stage(stage: Stage) -> String {
    match stage {
        Stage::Align => tr!(
            "Rimette uno sopra l'altro i canali rosso, verde e blu, spostati dall'atmosfera: toglie le frange colorate sui bordi. Serve quasi solo sulle immagini a colori riprese basse sull'orizzonte.",
            "Lays the red, green and blue channels back on top of each other after the atmosphere shifted them: removes the coloured fringes along the edges. Mostly needed on colour images taken low on the horizon."
        ),
        Stage::Bxt => tr!(
            "Usa BlurXTerminator di RC Astro (programma esterno, a pagamento) al posto della deconvoluzione interna.",
            "Uses RC Astro's BlurXTerminator (an external, paid program) instead of the built-in deconvolution."
        ),
        Stage::Deconv => tr!(
            "Toglie la sfocatura dovuta al telescopio e al seeing, ricostruendo il dettaglio fine. Va usata con misura: troppa crea anelli scuri sui bordi.",
            "Removes the blur from the telescope and the seeing, rebuilding the fine detail. Use it with restraint: too much leaves dark rings along the edges."
        ),
        Stage::Denoise => tr!(
            "Toglie la grana senza cancellare i dettagli. Alzala se dopo la nitidezza l'immagine sembra «sabbiosa».",
            "Removes the grain without erasing detail. Raise it if the image looks sandy after sharpening."
        ),
        Stage::Wavelet => tr!(
            "Rende più nitidi i dettagli di una certa grandezza: le prime righe agiscono sui più fini, le ultime sulle strutture grandi. Lo strumento classico di RegiStax.",
            "Sharpens details of a given size: the first rows act on the finest, the last ones on large structures. The classic RegiStax tool."
        ),
        Stage::Smart => tr!(
            "Nitidezza appresa da migliaia di immagini: aggiunge quella che manca, senza esagerare né amplificare il rumore. Di solito basta questa.",
            "Sharpening learned from thousands of images: adds what is missing without overdoing it or amplifying the noise. Usually this one is enough."
        ),
        Stage::Contrast => tr!(
            "Fa risaltare bande, macchie e crateri alzando il contrasto locale, senza bruciare le parti chiare.",
            "Brings out belts, spots and craters by raising the local contrast, without blowing out the bright parts."
        ),
        Stage::Dering => tr!(
            "Toglie l'anello scuro che la nitidezza lascia lungo il bordo del pianeta o di un cratere: dipingilo col pennello e sparisce.",
            "Removes the dark ring that sharpening leaves along the edge of a planet or a crater: paint over it with the brush and it goes."
        ),
        Stage::Tone => tr!(
            "Sceglie dove sta il nero, dove il bianco e quanto sono chiari i toni medi, come nei programmi di fotografia.",
            "Sets where black and white are and how bright the midtones are, as in photo editors."
        ),
        Stage::Curves => tr!(
            "Una curva per schiarire o scurire con precisione certi toni (per esempio solo le ombre).",
            "A curve to brighten or darken certain tones precisely (for instance only the shadows)."
        ),
        Stage::PhotoColor => tr!(
            "Porta i colori a quelli veri del pianeta, misurati da sonde e grandi telescopi.",
            "Brings the colours to the planet's true ones, as measured by space probes and large telescopes."
        ),
        Stage::Color => tr!(
            "Bilancia i colori e regola la saturazione.",
            "Balances the colours and sets the saturation."
        ),
        Stage::Layers => tr!(
            "Regolazioni diverse in una zona sola dell'immagine (per esempio più nitidezza al centro del disco o sugli anelli).",
            "Different adjustments in one area of the image only (for instance more sharpening at the centre of the disk or on the rings)."
        ),
        Stage::Mineral => tr!(
            "Esalta i colori dei minerali della Luna, per vedere le diverse colate di lava.",
            "Enhances the colours of the Moon's minerals, to tell the different lava flows apart."
        ),
        Stage::Rings => tr!(
            "Regolazioni proprie per gli anelli di Saturno, trovati da soli.",
            "Separate adjustments for Saturn's rings, found automatically."
        ),
        Stage::Moons => tr!(
            "Regolazioni proprie per le lune accanto al pianeta, trovate da sole.",
            "Separate adjustments for the moons beside the planet, found automatically."
        ),
        Stage::SunColor => tr!(
            "Dà al Sole un falso colore (arancio, oro…), come nelle immagini in H-alfa.",
            "Gives the Sun a false colour (orange, gold…), as in H-alpha images."
        ),
        Stage::Prominence => tr!(
            "Rende visibili le protuberanze fuori dal bordo del Sole, molto più deboli del disco, e può invertire il disco.",
            "Makes the prominences outside the Sun's edge visible, much fainter than the disk, and can invert the disk."
        ),
    }
}
