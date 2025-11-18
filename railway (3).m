%======================================================================
% rail_crack_detection_octave.m
% Enhanced rail-crack detection (Octave-compatible)
%   • Multi-scale adaptive threshold + Otsu + edge guidance
%   • Red bounding boxes + red skeleton lines (no cyan overlay)
%   • CSV export, optional mm/pixel scale, annotated image save
%======================================================================
clear; close all; clc;

% -------------------- Try to load Image package --------------------
try
    pkg load image;
catch
    warning('Image package not loaded. Install with "pkg install -forge image".');
end

% ------------------- USER-TUNABLE PARAMETERS ----------------------
minBlobAreaBase     = 12;          % minimum blob area (px)
elongationThresh    = 1.8;         % major/minor ratio
solidityThresh      = 0.85;        % solidity filter
minSkelLenPx        = 6;           % minimum skeleton length (px)

displayResults      = true;
saveResults         = true;
askScale            = true;        % ask for mm/pixel
outputPrefix        = 'annotated_';

% Multi-scale parameters
gaussSigmas         = [0.8, 1.6, 2.8];
adaptiveWindow      = 35;          % odd window for local mean
adaptiveOffsets     = [6, 12, 20];
closeSizes          = [3, 7, 13];
% -----------------------------------------------------------------

fprintf('Select image file (JPEG/PNG/BMP/TIFF)...\n');
[filename, pathname] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff'}, ...
                                 'Select an image');
if isequal(filename,0)
    disp('User cancelled.'); return;
end
imgPath = fullfile(pathname, filename);

% --------------------------- Read image ---------------------------
try
    Irgb = imread(imgPath);
catch err
    error('Cannot read image %s\n%s', imgPath, err.message);
end
Iorig = Irgb;

% ----------------------- Optional scale ---------------------------
scale_mm_per_pixel = [];
if askScale
    s = input('Enter scale (mm per pixel) or press Enter to skip: ','s');
    if ~isempty(s)
        val = str2double(s);
        if ~isnan(val) && val > 0
            scale_mm_per_pixel = val;
            fprintf('Using scale: %.6f mm/pixel\n', scale_mm_per_pixel);
        else
            disp('Invalid scale – proceeding without real-world units.');
        end
    end
end

% ---------------------- Grayscale conversion ----------------------
if ndims(Irgb) == 3
    Igray = 0.2989*double(Irgb(:,:,1)) + 0.5870*double(Irgb(:,:,2)) + ...
            0.1140*double(Irgb(:,:,3));
else
    Igray = double(Irgb);
end
Igray = uint8(Igray);
[m, n] = size(Igray);

% ------------------- Multi-scale detection ------------------------
maskAll = false(m,n);

for sIdx = 1:length(gaussSigmas)
    sigma = gaussSigmas(sIdx);
    klen  = max(3, ceil(6*sigma));
    if mod(klen,2)==0, klen = klen+1; end
    half  = (klen-1)/2;
    x     = -half:half;
    g1d   = exp(-x.^2/(2*sigma^2));
    g1d   = g1d / sum(g1d);

    % separable blur
    Iblur = conv2(double(Igray), g1d', 'same');
    Iblur = conv2(Iblur, g1d, 'same');
    Iblur = uint8(Iblur);

    % ---- local adaptive mean ----
    w   = adaptiveWindow;
    if mod(w,2)==0, w = w+1; end
    pad = floor(w/2);
    Ipad = padarray(Iblur, [pad pad], 'symmetric');
    localMean = zeros(m,n);
    for r = 1:m
        rows = r:(r+w-1);
        for c = 1:n
            cols = c:(c+w-1);
            block = Ipad(rows, cols);
            localMean(r,c) = mean(block(:));
        end
    end

    for off = adaptiveOffsets
        BW_local = double(Iblur) < (localMean - off);
        % auto-detect if cracks are brighter
        if mean(Iblur(BW_local)) > mean(Iblur(~BW_local))
            BW_local = ~BW_local;
        end

        % ---- Otsu complement ----
        try
            lvl = graythresh(Iblur);
            BW_otsu = Iblur < uint8(lvl*255);
        catch
            mu = mean(Iblur(:)); sd = std(double(Iblur(:)));
            BW_otsu = Iblur < uint8(mu - 0.3*sd);
        end

        % ---- Edge guidance (Canny or Sobel) ----
        try
            edgeMask = edge(Iblur,'canny');
        catch
            hx = [-1 0 1; -2 0 2; -1 0 1]; hy = hx';
            gx = conv2(double(Iblur),hx,'same');
            gy = conv2(double(Iblur),hy,'same');
            gmag = sqrt(gx.^2 + gy.^2);
            edgeMask = gmag > (mean(gmag(:)) + std(gmag(:)));
        end
        try
            edgeDil = imdilate(edgeMask, ones(3));
        catch
            edgeDil = conv2(double(edgeMask), ones(3), 'same') > 0;
        end

        % ---- Combine masks ----
        mask = (BW_local | BW_otsu) & (edgeDil | BW_local);

        % ---- Hole fill & tiny removal ----
        try, mask = imfill(mask,'holes'); catch, end
        try
            mask = bwareaopen(mask, max(4, round(minBlobAreaBase/2)));
        catch
            [Ltmp, ntmp] = bwlabel(mask);
            sttmp = regionprops(Ltmp,'Area');
            mask2 = false(size(mask));
            for ii=1:ntmp
                if sttmp(ii).Area >= max(4, round(minBlobAreaBase/2))
                    mask2(Ltmp==ii) = true;
                end
            end
            mask = mask2;
        end

        % ---- Multi-scale closing ----
        for cs = closeSizes
            se = ones(cs);
            try
                mask = imclose(mask, se);
            catch
                mask = imdilate(mask, se);
                mask = imerode(mask, se);
            end
        end

        maskAll = maskAll | mask;
    end
end

% --------------------- Final cleanup ------------------------------
try
    maskAll = bwareaopen(maskAll, minBlobAreaBase);
catch
    [Ltmp, ntmp] = bwlabel(maskAll);
    sttmp = regionprops(Ltmp,'Area');
    BWtmp = false(size(maskAll));
    for ii=1:ntmp
        if sttmp(ii).Area >= minBlobAreaBase
            BWtmp(Ltmp==ii) = true;
        end
    end
    maskAll = BWtmp;
end

[L, numComp] = bwlabel(maskAll);
if numComp == 0
    fprintf('No candidate regions found. Try lowering thresholds.\n');
    return;
end

stats = regionprops(L, 'Area','BoundingBox','MajorAxisLength','MinorAxisLength',...
                    'Eccentricity','Solidity','Perimeter','Centroid','PixelIdxList');

% --------------------- Feature extraction & filtering -------------
results = {};
for k = 1:length(stats)
    st = stats(k);
    if st.Area < minBlobAreaBase, continue; end

    if st.MinorAxisLength > 0
        elong = st.MajorAxisLength / (st.MinorAxisLength + eps);
    else
        elong = st.Eccentricity / (1 - st.Eccentricity + eps);
    end
    solidity = st.Solidity;

    compMask = false(size(maskAll));
    compMask(st.PixelIdxList) = true;

    try
        skel = bwmorph(compMask,'thin',Inf);
        skelLen = sum(skel(:));
    catch
        skelLen = st.MajorAxisLength;
    end

    approxWidth = st.Area / (skelLen + eps);

    isCrack = (elong > elongationThresh && st.Area >= minBlobAreaBase) || ...
              (solidity < solidityThresh && st.Area >= 2*minBlobAreaBase) || ...
              (skelLen >= minSkelLenPx);

    if isCrack
        rec.id          = k;
        rec.area        = st.Area;
        rec.bbox        = st.BoundingBox;
        rec.major       = st.MajorAxisLength;
        rec.minor       = st.MinorAxisLength;
        rec.ecc         = st.Eccentricity;
        rec.solidity    = solidity;
        rec.centroid    = st.Centroid;
        rec.skelLen     = skelLen;
        rec.widthPx     = approxWidth;
        rec.PixelIdxList= st.PixelIdxList;

        if ~isempty(scale_mm_per_pixel)
            rec.length_mm = skelLen * scale_mm_per_pixel;
            rec.width_mm  = approxWidth * scale_mm_per_pixel;
        else
            rec.length_mm = NaN;
            rec.width_mm  = NaN;
        end
        results{end+1} = rec;
    end
end

numDetected = length(results);
fprintf('\nDetected candidate crack regions: %d\n', numDetected);

% --------------------- Severity scoring ---------------------------
for i = 1:numDetected
    r = results{i};
    if r.skelLen > 250
        severity = 'Extreme';
    elseif r.skelLen > 80
        severity = 'Severe';
    else
        severity = 'Moderate';
    end
    results{i}.severity = severity;
end

% --------------------- Visualization (RED) -----------------------
Ioverlay = Iorig;
if size(Ioverlay,3) == 1
    Ioverlay = cat(3, Ioverlay, Ioverlay, Ioverlay);
end

if displayResults
    fig = figure('Name','Crack Detection – RED MARKINGS','Position',[100 100 900 700]);
    imshow(Ioverlay); hold on;

    for i = 1:numDetected
        r = results{i};

        % ---- RED bounding box ----
        rectangle('Position',r.bbox,'EdgeColor','r','LineWidth',2.5);

        % ---- RED skeleton line ----
        compMask = false(size(maskAll));
        compMask(r.PixelIdxList) = true;
        try
            sk = bwmorph(compMask,'thin',Inf);
            [sy,sx] = find(sk);
            if ~isempty(sx)
                plot(sx, sy, 'r-', 'LineWidth',1.8);
            end
        catch
            % fallback: draw major axis line
            c = r.centroid; len = r.major/2;
            ang = linspace(0,2*pi,50);
            ex = c(1) + len*cos(ang);
            ey = c(2) + len*sin(ang);
            plot(ex, ey, 'r-', 'LineWidth',1.5);
        end

        % ---- Yellow label ----
        txt = sprintf('ID:%d | %s', i, r.severity);
        text(r.centroid(1)+8, r.centroid(2)-8, txt, ...
             'Color','yellow','FontSize',10,'FontWeight','bold',...
             'BackgroundColor',[0.6 0 0],'Margin',2);
    end

    title(sprintf('Detected %d Crack(s) – Marked in RED', numDetected),...
          'Color','r','FontSize',14,'FontWeight','bold');
    hold off;
end

% --------------------- Console & CSV output -----------------------
if numDetected > 0
    fprintf('\nID\tArea\tSkelPx\tWidthPx\tSolidity\tSeverity\tLength_mm\n');
    [p,nm,ext] = fileparts(imgPath);

    if saveResults
        csvFile = fullfile(p, [outputPrefix nm '.csv']);
        fid = fopen(csvFile,'w');
        if fid == -1
            warning('Cannot open CSV file: %s', csvFile);
        else
            fprintf(fid,'ID,Area,SkelPx,WidthPx,Solidity,Severity,Length_mm,Width_mm\n');
        end
    else
        fid = -1;
    end

    for i = 1:numDetected
        r = results{i};

        % length string/value
        if isnan(r.length_mm)
            lenStr = 'N/A';
            lenVal = 0;
        else
            lenStr = sprintf('%.2f', r.length_mm);
            lenVal = r.length_mm;
        end

        % width value
        if isnan(r.width_mm)
            widVal = 0;
        else
            widVal = r.width_mm;
        end

        % console
        fprintf('%d\t%.1f\t%d\t%.2f\t%.2f\t\t%s\t\t%s\n',...
                i, r.area, round(r.skelLen), r.widthPx, r.solidity, r.severity, lenStr);

        % CSV
        if fid ~= -1
            fprintf(fid,'%d,%.1f,%d,%.2f,%.2f,%s,%.3f,%.3f\n',...
                    i, r.area, round(r.skelLen), r.widthPx, r.solidity, r.severity, lenVal, widVal);
        end
    end

    if fid ~= -1
        fclose(fid);
        fprintf('CSV saved: %s\n', csvFile);
    end
else
    fprintf('No cracks passed filters. Try lowering minBlobAreaBase or adaptiveOffsets.\n');
end

% --------------------- Save annotated image -----------------------
if saveResults && numDetected > 0
    try
        drawnow;
        frame = getframe(fig);
        outImg = frame2im(frame);
        outFile = fullfile(p, [outputPrefix nm '.png']);
        imwrite(outImg, outFile);
        fprintf('Annotated image saved: %s\n', outFile);
    catch err
        warning('Figure capture failed (%s). Saving overlay matrix.', err.message);
        outFile2 = fullfile(p, [outputPrefix nm '_overlay.png']);
        imwrite(Ioverlay, outFile2);
        fprintf('Overlay fallback saved: %s\n', outFile2);
    end
end

disp('Processing complete. Cracks are marked in RED.');
