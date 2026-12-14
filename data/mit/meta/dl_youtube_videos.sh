#!/bin/sh

youtube_urls="bDOgoo5Ne5c wSoTDjZGVBs t9mPvClDNp0 w9pm0vsvPoY rSQV67LNPSE RG1EZp-l1Mo 0iCYW2mG8-I Fp1b00t7YYU YduNeU4Si7M AgR6TSKitMo P-EiBZ6xljo 78aqHRAK8Qs hqka1uoDunU MTgwg047SoE Xae-2BYWNzk tzo4FmdP764 6uUG3UCZzF4 eEHReL5eSVA _MT0lk4V1yM TqAK0kxqb8Q I-Pm1J-8mXQ RwG7NqLWtEM G7ly_ReYeEk mz14svB5wsk hdfcYIxzzFc BFFSZi3vz5w uht1Ngzf2uA u-TivFYh9Hg 6e283SktiPo 8C5ARNIQGLc 4YouQI_YF2Q zJxS8ef-Kow 4HbIF3TmDtA VfqloKVGcoQ WVwN0e8oUx8 LhQBUu-eW_Y 1UXuK0KtVyk zbwnoTMwpVg RaXhN7BxAvM jdkQvcqkvWc _OWt8G2M1AE btrFZxnlVho 7oFXUcs0D8c DU0Ue-gAjU4 QIMo0jFbfQs f1PDzTHSSV4 Je4-96Els6g ixk_lqgyhrU uMiewXDvBiY GmsajgnQ6pc e6djeldtONc gDRL9Ut515A 7DniDRo7gfI 9co3JzUWZ_w 1RZaTFuVKzg XUwZzEhEGsQ I5oOkq-bYlg 3Vhy4nW7oNs La2Qvn65aeY Rfm1UfngE-8 8QlqZA0V5pY o0bPPTsqph4 bTTjI2Glaj8 SzC4jrM__Do MIaM85_bHnw P7m37wE9w-s F9Ks3CT4Ggs xGSXXmXNKA8 FYf1dic8iY4 wecue5qdckk pR-xdCu81ag ycSycRPYngk L8NGOUrw8UU o0B7oqHiJvY qR-qImAv3cY 1gXW8nUjGek tzGFveoin00 b1mQHftue1c aSSc3J2Pj_c jk43R2GIKHU YHRzSvJff0o GiA20nnsqv4 JhepFpeIRHQ pdJc5nwn29I JhFz2LuyMXg s8HWcDX_KHY EcHyoJ7IoZs gcomOLOdQVQ 68nw7WZnC-k wyWKaFw7GLs" 

for word in $youtube_urls
do
	youtube-dl -o "%(title)s.%(ext)s" $word --restrict-filenames
	#youtube-dl http://www.youtube.com/v/$word&vq=hd720
done
